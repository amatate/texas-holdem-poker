import copy
import json
import tempfile
import unittest
from pathlib import Path

from poker_engine import InvalidStateError, PokerEngine
from poker_session import (
    HumanAction,
    PokerSession,
    SessionInputError,
    SessionResult,
    parse_human_action,
)
from session_render import SessionRenderError, render_session_result


def make_session_result(**overrides):
    values = {
        "ok": True,
        "public_state": {"players": [{"name": "You", "chips": 1000}]},
        "actions_since_cursor": ({"event_id": 1, "type": "action", "player": "You"},),
        "legal_actions": {"actions": ["check", "fold"]},
        "hand_finished": False,
        "tournament_finished": False,
        "next_hand_started": False,
        "cursor": 1,
        "error": None,
    }
    values.update(overrides)
    return SessionResult(**values)


class TestHumanActionParsing(unittest.TestCase):
    def test_normalizes_supported_user_phrases_before_engine_submission(self):
        """Catches a parser regression that sends variants as unsupported actions."""
        self.assertEqual(parse_human_action(" CALL "), HumanAction("call"))
        self.assertEqual(parse_human_action("check"), HumanAction("check"))
        self.assertEqual(parse_human_action("Fold"), HumanAction("fold"))
        self.assertEqual(parse_human_action("raise 100"), HumanAction("raise", 100))
        self.assertEqual(parse_human_action("  raise100  "), HumanAction("raise", 100))
        self.assertEqual(parse_human_action("all in"), HumanAction("all_in"))
        self.assertEqual(parse_human_action("ALLIN"), HumanAction("all_in"))
        self.assertEqual(parse_human_action("all-in"), HumanAction("all_in"))

    def test_rejects_missing_or_nonpositive_raise_amount_before_engine_submission(self):
        """Catches accepting a raise that cannot be represented as a legal raise-to amount."""
        for text in ("raise", "raise 0", "raise -1", "raise 01", "raise 1.5", "raise one"):
            with self.subTest(text=text):
                with self.assertRaises(SessionInputError):
                    parse_human_action(text)

    def test_rejects_unknown_user_action_with_typed_input_error(self):
        """Catches a generic parser failure that session callers cannot turn into a retry packet."""
        with self.assertRaisesRegex(SessionInputError, "unsupported poker action: dance"):
            parse_human_action("dance")


class TestSessionResultContract(unittest.TestCase):
    def test_serializes_only_required_packet_fields_with_json_safe_collections(self):
        """Catches packet drift or tuple leakage at the JSON session boundary."""
        payload = make_session_result().to_dict()
        self.assertEqual(
            set(payload),
            {
                "ok",
                "public_state",
                "actions_since_cursor",
                "legal_actions",
                "hand_finished",
                "tournament_finished",
                "next_hand_started",
                "cursor",
                "error",
            },
        )
        self.assertIsInstance(payload["actions_since_cursor"], list)
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_to_dict_detaches_nested_state_from_the_immutable_result(self):
        """Catches callers mutating a rendered packet and thereby rewriting session-owned data."""
        result = make_session_result()
        payload = result.to_dict()
        payload["public_state"]["players"][0]["chips"] = 0
        payload["actions_since_cursor"][0]["type"] = "tampered"
        payload["legal_actions"]["actions"].append("call")

        fresh_payload = result.to_dict()
        self.assertEqual(fresh_payload["public_state"]["players"][0]["chips"], 1000)
        self.assertEqual(fresh_payload["actions_since_cursor"][0]["type"], "action")
        self.assertEqual(fresh_payload["legal_actions"]["actions"], ["check", "fold"])


class TestSessionLoop(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

    def make_engine(self, *, seed=121, dealer_button=0, engine_type=PokerEngine):
        state_path = Path(self.temporary_directory.name) / f"state-{seed}.json"
        engine = engine_type(state_file=state_path)
        engine.init_game(
            ["You", "Alice", "Bob"], rng_seed=seed, dealer_button=dealer_button
        )
        return engine

    def test_accepted_action_runs_every_intervening_npc_and_returns_events_once(self):
        """Catches stopping after one NPC or replaying already-consumed public events."""
        engine = self.make_engine()
        session = PokerSession(engine, viewer="You")

        result = session.act("call", cursor=0)

        event_ids = [event["event_id"] for event in result.actions_since_cursor]
        self.assertTrue(result.ok)
        self.assertGreaterEqual(len(event_ids), 3)
        self.assertEqual(event_ids, list(range(1, result.cursor + 1)))
        self.assertEqual(len(event_ids), len(set(event_ids)))
        self.assertTrue(
            result.hand_finished
            or result.public_state["current_player_name"] == "You"
        )
        self.assertEqual(
            [event["player"] for event in result.actions_since_cursor if event["type"] == "action"][:3],
            ["You", "Alice", "Bob"],
        )

        repeated = session.show(cursor=result.cursor)
        self.assertTrue(repeated.ok)
        self.assertEqual(repeated.actions_since_cursor, ())
        self.assertEqual(repeated.cursor, result.cursor)

    def test_engine_rejection_preserves_file_cursor_and_does_not_run_npcs(self):
        """Catches an invalid human raise advancing NPCs or persisting a partial step."""
        engine = self.make_engine(seed=122)
        session = PokerSession(engine, viewer="You")
        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()

        result = session.act("raise 1", cursor=0)

        self.assertFalse(result.ok)
        self.assertEqual(result.cursor, 0)
        self.assertEqual(result.actions_since_cursor, ())
        self.assertEqual(result.error["code"], "INVALID_ACTION")
        self.assertTrue(result.error["retryable"])
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)
        self.assertEqual(engine.state["strategy_rng_counter"], 0)

    def test_parse_failure_uses_same_packet_and_does_not_run_npcs(self):
        """Catches malformed text escaping as an exception or consuming session state."""
        engine = self.make_engine(seed=123)
        session = PokerSession(engine, viewer="You")
        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()

        result = session.act("raise", cursor=0)

        self.assertEqual(
            set(result.to_dict()),
            {
                "ok", "public_state", "actions_since_cursor", "legal_actions",
                "hand_finished", "tournament_finished", "next_hand_started",
                "cursor", "error",
            },
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.cursor, 0)
        self.assertEqual(result.actions_since_cursor, ())
        self.assertEqual(result.error["code"], "INVALID_INPUT")
        self.assertTrue(result.error["retryable"])
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)

    def test_human_action_out_of_turn_is_rejected_without_running_current_npc(self):
        """Catches the session treating a rejected human action as permission to run NPCs."""
        engine = self.make_engine(seed=124, dealer_button=1)
        self.assertEqual(engine.get_current_player_name(), "Alice")
        session = PokerSession(engine, viewer="You")
        before_state = copy.deepcopy(engine.state)

        result = session.act("call", cursor=0)

        self.assertFalse(result.ok)
        self.assertEqual(result.error["code"], "INVALID_ACTION")
        self.assertEqual(result.cursor, 0)
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state["strategy_rng_counter"], 0)

    def test_cursor_must_be_an_exact_in_range_public_event_id(self):
        """Catches booleans, negatives, or future cursors silently dropping audit events."""
        engine = self.make_engine(seed=125)
        session = PokerSession(engine, viewer="You")

        for cursor in (True, -1, 1):
            with self.subTest(cursor=cursor):
                result = session.show(cursor=cursor)
                self.assertFalse(result.ok)
                self.assertEqual(result.error["code"], "INVALID_CURSOR")
                self.assertFalse(result.error["retryable"])
                self.assertEqual(result.cursor, cursor)
                self.assertEqual(result.actions_since_cursor, ())

    def test_show_is_strictly_read_only(self):
        """Catches observation changing RNG, events, state, or the persisted file."""
        engine = self.make_engine(seed=126)
        session = PokerSession(engine, viewer="You")
        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()

        result = session.show(cursor=0)

        self.assertTrue(result.ok)
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)

    def test_serialized_packet_contains_only_viewer_private_cards(self):
        """Catches raw engine state or NPC strategy internals crossing the session boundary."""
        engine = self.make_engine(seed=127)
        opponent_cards = {
            name: list(engine.player_by_name(name)["hole_cards"])
            for name in ("Alice", "Bob")
        }
        session = PokerSession(engine, viewer="You")

        payload = json.dumps(session.act("call", cursor=0).to_dict(), sort_keys=True)

        for forbidden_key in (
            '"deck"', '"profile"', '"memory"', '"decision_traces"',
            '"private_trace"', '"weights"', '"draw"', '"debug"',
        ):
            self.assertNotIn(forbidden_key, payload)
        for cards in opponent_cards.values():
            self.assertNotIn(json.dumps(cards), payload)
        self.assertIn(
            json.dumps(engine.player_by_name("You")["hole_cards"]), payload
        )

    def test_npc_strategy_failure_is_nonretryable_and_never_leaks_private_details(self):
        """Catches an NPC strategy exception escaping or exposing private diagnostics."""

        class BrokenStrategyEngine(PokerEngine):
            def choose_npc_action(self, player_name):
                raise InvalidStateError("private weights draw deck profile")

        engine = self.make_engine(seed=128, engine_type=BrokenStrategyEngine)
        session = PokerSession(engine, viewer="You")

        result = session.act("call", cursor=0)
        payload = json.dumps(result.to_dict(), sort_keys=True)

        self.assertFalse(result.ok)
        self.assertFalse(result.error["retryable"])
        self.assertEqual(result.error["code"], "NPC_STRATEGY_ERROR")
        self.assertNotIn("private weights", payload)
        self.assertEqual(
            [event["player"] for event in result.actions_since_cursor if event["type"] == "action"],
            ["You"],
        )


class TestSessionPreferencesAndContinuation(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

    def make_engine(
        self,
        names=("You", "Alice"),
        *,
        seed=1,
        dealer_button=0,
        start_chips=1000,
        suffix="state",
    ):
        state_path = Path(self.temporary_directory.name) / f"{suffix}.json"
        engine = PokerEngine(state_file=state_path)
        engine.init_game(
            names,
            start_chips=start_chips,
            rng_seed=seed,
            dealer_button=dealer_button,
        )
        # NPC replay currently includes the persisted game identity. Keep this
        # fixture deterministic until the session init contract owns identity.
        engine.state["game_id"] = "session-task3-fixture"
        engine.save_state()
        return engine

    def test_default_fold_continues_through_finish_and_auto_next_packet(self):
        """Catches a folded viewer losing the rest of the hand or its end-stack audit."""
        engine = self.make_engine(
            ("You", "Alice", "Bob", "Casey"), dealer_button=1, suffix="fold"
        )
        session = PokerSession(engine, viewer="You")

        result = session.act("fold", cursor=0)

        events = list(result.actions_since_cursor)
        finished = [
            event for event in events
            if event["type"] == "hand_finished" and event["hand_count"] == 1
        ]
        self.assertTrue(result.ok)
        self.assertTrue(result.hand_finished)
        self.assertTrue(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 2)
        self.assertTrue(any(
            event["type"] == "action" and event["player"] != "You"
            for event in events
            if event["hand_count"] == 1
        ))
        self.assertEqual(len(finished), 1)
        self.assertEqual(
            sum(finished[0]["end_stacks"].values()),
            4000,
        )

    def test_disabled_fold_continuation_stops_then_resume_finishes_hand(self):
        """Catches continue_after_fold=false being ignored or stranding an NPC turn."""
        engine = self.make_engine(
            ("You", "Alice", "Bob", "Casey"), dealer_button=1, suffix="resume"
        )
        session = PokerSession(engine, viewer="You")
        configured = session.configure({
            "continue_after_fold": False,
            "auto_next_hand": False,
        })
        self.assertTrue(configured.ok)

        stopped = session.act("fold", cursor=0)

        self.assertTrue(stopped.ok)
        self.assertFalse(stopped.hand_finished)
        self.assertFalse(stopped.next_hand_started)
        self.assertEqual(
            [event["player"] for event in stopped.actions_since_cursor
             if event["type"] == "action"],
            ["You"],
        )
        self.assertNotEqual(stopped.public_state["current_player_name"], "You")

        resumed = session.resume(cursor=stopped.cursor)
        self.assertTrue(resumed.ok)
        self.assertTrue(resumed.hand_finished)
        self.assertFalse(resumed.next_hand_started)
        self.assertEqual(resumed.public_state["round"], "finished")
        self.assertTrue(any(
            event["type"] == "action" and event["player"] != "You"
            for event in resumed.actions_since_cursor
        ))
        self.assertTrue(any(
            event["type"] == "hand_finished"
            for event in resumed.actions_since_cursor
        ))

    def test_auto_next_preserves_finished_events_and_advances_new_npcs_to_viewer(self):
        """Catches auto-deal erasing the old snapshot or stopping on a new-hand NPC."""
        engine = self.make_engine(seed=2, suffix="two-snapshot")
        session = PokerSession(engine, viewer="You")

        result = session.act("fold", cursor=0)

        self.assertTrue(result.hand_finished)
        self.assertTrue(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 2)
        self.assertEqual(result.public_state["round"], "preflop")
        self.assertEqual(result.public_state["current_player_name"], "You")
        old_types = [
            event["type"] for event in result.actions_since_cursor
            if event["hand_count"] == 1
        ]
        self.assertEqual(
            old_types,
            ["action", "uncalled_return", "pot_award", "hand_finished"],
        )
        self.assertEqual(
            [event["player"] for event in result.actions_since_cursor
             if event["type"] == "action" and event["hand_count"] == 2],
            ["Alice"],
        )
        self.assertIsNotNone(result.legal_actions)

        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()
        idle = session.resume(cursor=result.cursor)
        self.assertTrue(idle.ok)
        self.assertEqual(idle.actions_since_cursor, ())
        self.assertEqual(idle.legal_actions, result.legal_actions)
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)

    def test_auto_next_skips_npc_fold_win_and_reaches_viewer_without_confirmation(self):
        """Catches an NPC-only fold win stopping auto-play on a finished new hand."""
        engine = self.make_engine(seed=3, suffix="auto-next-fold-chain")
        engine.state["game_id"] = "session-final-fix"
        engine.save_state()
        session = PokerSession(engine, viewer="You")

        result = session.act("fold", cursor=0)

        self.assertTrue(result.ok)
        self.assertTrue(result.hand_finished)
        self.assertTrue(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 3)
        self.assertEqual(result.public_state["round"], "preflop")
        self.assertEqual(result.public_state["current_player_name"], "You")
        self.assertIsNotNone(result.legal_actions)
        finished = [
            event for event in result.actions_since_cursor
            if event["type"] == "hand_finished"
        ]
        self.assertEqual([event["hand_count"] for event in finished], [1, 2])
        self.assertEqual(
            [sum(event["end_stacks"].values()) for event in finished],
            [2000, 2000],
        )
        self.assertEqual(
            [event["player"] for event in result.actions_since_cursor
             if event["type"] == "action" and event["hand_count"] == 2],
            ["Alice"],
        )
        ids = [event["event_id"] for event in result.actions_since_cursor]
        self.assertEqual(ids, list(range(1, result.cursor + 1)))

    def test_auto_next_disabled_keeps_real_completed_hand_visible(self):
        """Catches auto_next_hand=false dealing despite a persisted user preference."""
        engine = self.make_engine(suffix="no-auto")
        session = PokerSession(engine, viewer="You")
        session.configure({"auto_next_hand": False})

        result = session.act("fold", cursor=0)

        self.assertTrue(result.hand_finished)
        self.assertFalse(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 1)
        self.assertEqual(result.public_state["round"], "finished")

    def test_finished_tournament_never_deals_another_hand(self):
        """Catches auto-next dealing after the rules engine identifies one survivor."""
        engine = self.make_engine(start_chips=10, seed=1, suffix="tournament")
        session = PokerSession(engine, viewer="You")

        result = session.act("all in", cursor=0)

        self.assertTrue(result.hand_finished)
        self.assertTrue(result.tournament_finished)
        self.assertFalse(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 1)
        self.assertEqual(result.public_state["round"], "finished")
        self.assertEqual(result.public_state["tournament_winner"], "Alice")
        self.assertEqual(
            [event["type"] for event in result.actions_since_cursor][-2:],
            ["elimination", "tournament_finished"],
        )

    def test_eliminated_viewer_stops_at_boundaries_and_resume_advances_one_hand(self):
        """Catches spectator mode falsely ending the tournament or running unbounded hands."""
        engine = self.make_engine(
            ("You", "Alice", "Bob"),
            start_chips=30,
            seed=2,
            suffix="spectator",
        )
        session = PokerSession(engine, viewer="You")

        busted = session.act("all in", cursor=0)

        self.assertTrue(busted.hand_finished)
        self.assertFalse(busted.tournament_finished)
        self.assertFalse(busted.next_hand_started)
        self.assertEqual(busted.public_state["hand_count"], 1)
        self.assertEqual(busted.public_state["round"], "finished")
        you = next(
            player for player in busted.public_state["players"]
            if player["name"] == "You"
        )
        self.assertEqual(you["chips"], 0)
        self.assertTrue(you["eliminated"])

        watched = session.resume(cursor=busted.cursor)

        self.assertTrue(watched.ok)
        self.assertTrue(watched.next_hand_started)
        self.assertTrue(watched.hand_finished)
        self.assertEqual(watched.public_state["hand_count"], 2)
        self.assertEqual(watched.public_state["round"], "finished")
        self.assertTrue(all(
            event["hand_count"] == 2 for event in watched.actions_since_cursor
        ))

    def test_configure_is_atomic_persisted_and_public_without_private_state(self):
        """Catches preference writes being transient, partial, or hidden from renderers."""
        engine = self.make_engine(suffix="preferences")
        session = PokerSession(engine, viewer="You")

        result = session.configure({
            "auto_next_hand": False,
            "continue_after_fold": False,
            "show_stacks_after_hand": False,
        })

        expected = {
            "auto_next_hand": False,
            "continue_after_fold": False,
            "show_stacks_after_hand": False,
        }
        self.assertTrue(result.ok)
        self.assertEqual(dict(result.public_state["session_preferences"]), expected)
        reloaded = PokerEngine(state_file=engine.state_file)
        reloaded.load_state()
        shown = PokerSession(reloaded, viewer="You").show()
        self.assertEqual(dict(shown.public_state["session_preferences"]), expected)
        payload = json.dumps(shown.to_dict(), sort_keys=True)
        self.assertNotIn('"profile"', payload)
        self.assertNotIn('"memory"', payload)

    def test_invalid_preferences_return_failure_without_state_or_file_changes(self):
        """Catches unknown keys or truthy non-booleans partially rewriting preferences."""
        engine = self.make_engine(suffix="bad-preferences")
        session = PokerSession(engine, viewer="You")

        for updates in (
            {"auto_next_hand": False, "mystery_mode": True},
            {"auto_next_hand": 1},
        ):
            with self.subTest(updates=updates):
                before_state = copy.deepcopy(engine.state)
                before_file = engine.state_file.read_bytes()

                result = session.configure(updates)

                self.assertFalse(result.ok)
                self.assertEqual(result.error["code"], "INVALID_PREFERENCE")
                self.assertTrue(result.error["retryable"])
                self.assertEqual(result.cursor, 0)
                self.assertEqual(result.actions_since_cursor, ())
                self.assertEqual(engine.state, before_state)
                self.assertEqual(engine.state_file.read_bytes(), before_file)

    def test_stack_display_preference_never_removes_hand_end_audit_event(self):
        """Catches a rendering preference mutating the immutable event ledger."""
        engine = self.make_engine(suffix="stack-audit")
        session = PokerSession(engine, viewer="You")
        session.configure({
            "auto_next_hand": False,
            "show_stacks_after_hand": False,
        })

        result = session.act("fold", cursor=0)

        finished = next(
            event for event in result.actions_since_cursor
            if event["type"] == "hand_finished"
        )
        self.assertEqual(
            dict(finished["end_stacks"]),
            {"You": 995, "Alice": 1005},
        )

    def test_auto_next_packet_keeps_cursor_complete_private_safe_and_chip_conserving(self):
        """Catches cross-hand packets skipping ids, leaking strategy state, or losing chips."""
        engine = self.make_engine(seed=2, suffix="packet")
        result = PokerSession(engine, viewer="You").act("fold", cursor=0)

        ids = [event["event_id"] for event in result.actions_since_cursor]
        self.assertEqual(ids, list(range(1, result.cursor + 1)))
        self.assertEqual(
            sum(player["chips"] for player in result.public_state["players"])
            + result.public_state["pot_total"],
            2000,
        )
        payload = json.dumps(result.to_dict(), sort_keys=True)
        for forbidden in ('"deck"', '"profile"', '"memory"', '"decision_traces"'):
            self.assertNotIn(forbidden, payload)

    def test_auto_next_showdown_events_are_complete_immutable_player_snapshots(self):
        """Catches next-hand dealing erasing cards or settlement needed to render showdown."""
        engine = self.make_engine(
            ("You", "Alice", "Bob"),
            start_chips=100,
            seed=2,
            suffix="showdown-snapshot",
        )
        engine.state["game_id"] = "session-review-showdown"
        engine.save_state()
        first_hole_cards = {
            player["name"]: list(player["hole_cards"])
            for player in engine.state["players"]
        }
        session = PokerSession(engine, viewer="You")
        cursor = 0

        for _ in range(10):
            shown = session.show(cursor=cursor)
            self.assertEqual(shown.public_state["current_player_name"], "You")
            action = (
                "check"
                if "check" in shown.legal_actions["actions"]
                else "call"
            )
            result = session.act(action, cursor=cursor)
            cursor = result.cursor
            if result.hand_finished:
                break
        else:
            self.fail("controlled legal hand did not reach showdown")

        self.assertTrue(result.next_hand_started)
        self.assertEqual(result.public_state["hand_count"], 2)
        snapshots = {
            event["player"]: event
            for event in result.to_dict()["actions_since_cursor"]
            if event["type"] == "showdown_player"
        }
        self.assertEqual(set(snapshots), {"You", "Bob"})
        self.assertEqual(
            snapshots["You"],
            {
                "event_id": 15,
                "event_schema_version": 2,
                "type": "showdown_player",
                "hand_count": 1,
                "player": "You",
                "hole_cards": ["Ah", "Ad"],
                "hand_rank_name": "One Pair",
                "score_repr": "(1, [14, 11, 8, 7])",
                "gross_payout": 205,
                "invested": 100,
                "uncalled_return": 0,
                "net_result": 105,
            },
        )
        self.assertEqual(
            snapshots["Bob"],
            {
                "event_id": 14,
                "event_schema_version": 2,
                "type": "showdown_player",
                "hand_count": 1,
                "player": "Bob",
                "hole_cards": ["10s", "5s"],
                "hand_rank_name": "High Card",
                "score_repr": "(0, [11, 10, 8, 7, 6])",
                "gross_payout": 0,
                "invested": 100,
                "uncalled_return": 0,
                "net_result": -100,
            },
        )
        for snapshot in snapshots.values():
            self.assertEqual(
                snapshot["gross_payout"] - snapshot["invested"],
                snapshot["net_result"],
            )
        payload = json.dumps(result.to_dict(), sort_keys=True)
        self.assertNotIn(
            json.dumps(first_hole_cards["Alice"]),
            payload,
        )
        self.assertNotEqual(
            list(result.public_state["players"][0]["hole_cards"]),
            first_hole_cards["You"],
        )

    def test_fold_finish_never_emits_or_leaks_hole_card_snapshots(self):
        """Catches complete showdown snapshots being mistakenly emitted on fold wins."""
        engine = self.make_engine(suffix="fold-no-cards")
        opponent_cards = list(engine.player_by_name("Alice")["hole_cards"])

        result = PokerSession(engine, viewer="You").act("fold", cursor=0)

        self.assertFalse(any(
            event["type"] == "showdown_player"
            for event in result.actions_since_cursor
            if event["hand_count"] == 1
        ))
        self.assertNotIn(
            json.dumps(opponent_cards),
            json.dumps(result.to_dict(), sort_keys=True),
        )

    def test_new_event_writes_are_strict_while_unversioned_legacy_events_load(self):
        """Catches additive legacy tolerance weakening the schema for current writes."""
        engine = self.make_engine(suffix="event-version")

        with self.assertRaisesRegex(InvalidStateError, "missing required fields"):
            engine.append_event(
                "showdown_player",
                player="You",
                hand_rank_name="One Pair",
                score_repr="(1, [14, 13, 9])",
            )
        with self.assertRaisesRegex(InvalidStateError, "missing required fields"):
            engine.append_event(
                "hand_finished",
                winners=["You"],
                pot_total=0,
            )

        legacy = copy.deepcopy(engine.state)
        legacy["event_log"] = [
            {
                "event_id": 1,
                "type": "showdown_player",
                "hand_count": 1,
                "player": "You",
                "hand_rank_name": "One Pair",
                "score_repr": "(1, [14, 13, 9])",
            },
            {
                "event_id": 2,
                "type": "hand_finished",
                "hand_count": 1,
                "winners": ["You"],
                "pot_total": 0,
            },
        ]
        migrated = engine.migrate_state(legacy)
        engine.validate_invariants(migrated)
        self.assertNotIn("event_schema_version", migrated["event_log"][0])

    def test_atomic_transition_cannot_append_an_unversioned_legacy_shape(self):
        """Catches current engine transitions disguising incomplete new events as legacy."""
        engine = self.make_engine(suffix="event-version-transition")
        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()

        def append_unversioned_event(state):
            state["event_log"].append({
                "event_id": 1,
                "type": "hand_finished",
                "hand_count": 1,
                "winners": ["You"],
                "pot_total": 0,
            })

        with self.assertRaisesRegex(InvalidStateError, "schema version"):
            engine.apply_and_save(append_unversioned_event)

        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)

    def test_versioned_end_stacks_validate_every_historical_hand_total(self):
        """Catches malformed or nonconserving old hand snapshots passing validation."""
        engine = self.make_engine(seed=2, suffix="end-stack-history")
        session = PokerSession(engine, viewer="You")

        first = session.act("fold", cursor=0)
        second = session.act("fold", cursor=first.cursor)

        finished = [
            event for event in engine.state["event_log"]
            if event["type"] == "hand_finished"
        ]
        self.assertEqual(len(finished), 2)
        self.assertTrue(all(
            event["event_schema_version"] == 2 for event in finished
        ))
        self.assertEqual(
            [sum(event["end_stacks"].values()) for event in finished],
            [2000, 2000],
        )
        engine.validate_invariants()

        invalid_snapshots = (
            {"You": 995},
            {"You": True, "Alice": 1999},
            {"You": -1, "Alice": 2001},
            {"You": 996, "Alice": 1005},
        )
        for end_stacks in invalid_snapshots:
            with self.subTest(end_stacks=end_stacks):
                candidate = copy.deepcopy(engine.state)
                target = next(
                    event for event in candidate["event_log"]
                    if event["type"] == "hand_finished"
                )
                target["end_stacks"] = end_stacks
                with self.assertRaises(InvalidStateError):
                    engine.validate_invariants(candidate)


class TestSessionRendering(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

    def make_engine(
        self,
        names=("You", "Alice"),
        *,
        seed=1,
        dealer_button=0,
        start_chips=1000,
        suffix="render",
    ):
        engine = PokerEngine(
            state_file=Path(self.temporary_directory.name) / f"{suffix}.json"
        )
        engine.init_game(
            names,
            start_chips=start_chips,
            rng_seed=seed,
            dealer_button=dealer_button,
        )
        engine.state["game_id"] = "session-render-fixture"
        engine.save_state()
        return engine

    def play_controlled_showdown_with_auto_next(self):
        engine = self.make_engine(
            ("You", "Alice", "Bob"),
            start_chips=100,
            seed=2,
            suffix="showdown",
        )
        engine.state["game_id"] = "session-review-showdown"
        engine.save_state()
        session = PokerSession(engine, viewer="You")
        cursor = 0
        packets = []
        for _ in range(10):
            shown = session.show(cursor=cursor)
            action = "check" if "check" in shown.legal_actions["actions"] else "call"
            result = session.act(action, cursor=cursor)
            packets.append(result)
            cursor = result.cursor
            if result.hand_finished:
                return engine, result, packets
        self.fail("controlled legal hand did not reach showdown")

    def configure_real_side_pot_showdown(self, engine):
        contributions = {"You": 500, "Alice": 300, "Bob": 100}
        hole_cards = {
            "You": ["As", "Ks"],
            "Alice": ["Qc", "Qh"],
            "Bob": ["2c", "2d"],
        }
        community_cards = ["Qs", "Js", "10s", "3c", "4d"]
        engine.init_game(list(contributions), rng_seed=20, dealer_button=0)
        engine.state.update(
            round="showdown",
            community_cards=list(community_cards),
            pot=sum(contributions.values()),
            current_player=-1,
        )
        for player in engine.state["players"]:
            invested = contributions[player["name"]]
            player.update(
                hole_cards=list(hole_cards[player["name"]]),
                chips=1000 - invested,
                current_bet=0,
                total_bet_in_hand=invested,
                folded=False,
                all_in=False,
            )
        overridden_cards = set(community_cards)
        for cards in hole_cards.values():
            overridden_cards.update(cards)
        engine.state["deck"] = [
            card for card in engine.state["deck"] if card not in overridden_cards
        ]
        engine.state["initial_total_chips"] = 3000
        engine.execute_showdown()

    def test_npc_turn_show_renders_current_snapshot_without_legal_actions(self):
        """Catches a read-only NPC-turn packet rendering as an empty response."""
        engine = self.make_engine(
            ("You", "Alice", "Bob"),
            dealer_button=1,
            suffix="npc-current-state",
        )
        self.assertEqual(engine.get_current_player_name(), "Alice")
        result = PokerSession(engine, viewer="You").show(cursor=0)
        self.assertIsNone(result.legal_actions)

        rendered = render_session_result(result)

        own_cards = engine.player_by_name("You")["hole_cards"]
        self.assertIn("Current hand: 1 — Preflop", rendered)
        self.assertIn("Board: —", rendered)
        self.assertIn("Pot: 15", rendered)
        self.assertIn("Current stacks: You 990 | Alice 1000 | Bob 995", rendered)
        self.assertIn("Your cards: " + " ".join(own_cards), rendered)
        self.assertIn("To act: Alice", rendered)
        self.assertNotIn("Legal actions:", rendered)

    def test_finished_eliminated_viewer_packet_still_renders_current_snapshot(self):
        """Catches a finished spectator packet hiding the final public table and viewer cards."""
        engine = self.make_engine(
            start_chips=10,
            seed=1,
            suffix="finished-current-state",
        )
        result = PokerSession(engine, viewer="You").act("all in", cursor=0)
        self.assertTrue(result.tournament_finished)
        self.assertIsNone(result.legal_actions)

        rendered = render_session_result(result)

        own_player = next(
            player for player in result.public_state["players"]
            if player["name"] == "You"
        )
        self.assertIn("Current hand: 1 — Finished", rendered)
        self.assertIn("Board:", rendered)
        self.assertIn("Pot: 0", rendered)
        self.assertIn("Current stacks: You 0 | Alice 20", rendered)
        self.assertIn("Your cards: " + " ".join(own_player["hole_cards"]), rendered)
        self.assertNotIn("Legal actions:", rendered)

    def test_finished_snapshot_labels_the_actual_session_viewers_cards(self):
        """Catches showdown rendering hard-coding You as the viewer when several hands are public."""
        engine = self.make_engine(
            start_chips=10,
            seed=1,
            suffix="named-viewer-current-state",
        )
        PokerSession(engine, viewer="You").act("all in", cursor=0)
        result = PokerSession(engine, viewer="Alice").show(cursor=0)

        rendered = render_session_result(result)

        alice_cards = " ".join(engine.player_by_name("Alice")["hole_cards"])
        you_cards = " ".join(engine.player_by_name("You")["hole_cards"])
        self.assertIn("Your cards: " + alice_cards, rendered)
        self.assertNotIn("Your cards: " + you_cards, rendered)

    def test_error_packet_renders_each_event_then_current_snapshot_then_safe_error(self):
        """Catches error handling dropping current state or replaying its public event slice."""
        packet = make_session_result(
            ok=False,
            public_state={
                "schema_version": 2,
                "hand_count": 1,
                "round": "preflop",
                "community_cards": [],
                "pot_total": 25,
                "current_player_name": "Alice",
                "players": [
                    {"name": "You", "chips": 990, "hole_cards": ["Ah", "Kd"]},
                    {"name": "Alice", "chips": 985, "profile": "private"},
                ],
            },
            actions_since_cursor=(
                {
                    "event_id": 1,
                    "event_schema_version": 2,
                    "type": "action",
                    "hand_count": 1,
                    "player": "You",
                    "action": "call",
                    "amount_added": 10,
                    "street_total": 10,
                    "pot_total": 25,
                    "stack_after": 990,
                },
            ),
            legal_actions=None,
            cursor=1,
            error={
                "code": "NPC_STRATEGY_ERROR",
                "message": "NPC strategy could not safely select an action",
                "retryable": False,
                "internal": "private trace",
            },
        )

        rendered = render_session_result(packet)

        event_line = "#1 [Hand 1] You calls"
        current_line = "Current hand: 1 — Preflop"
        error_line = "Error NPC_STRATEGY_ERROR:"
        self.assertEqual(rendered.count(event_line), 1)
        self.assertIn(current_line, rendered)
        self.assertIn(error_line, rendered)
        self.assertLess(rendered.index(event_line), rendered.index(current_line))
        self.assertLess(rendered.index(current_line), rendered.index(error_line))
        self.assertIn("Your cards: Ah Kd", rendered)
        self.assertIn("To act: Alice", rendered)
        self.assertNotIn("private trace", rendered)
        self.assertNotIn("private", rendered)

    def test_real_showdown_auto_next_renders_all_events_before_new_hand_state(self):
        """Catches old-hand settlement being omitted or printed after the new deal."""
        _engine, result, _packets = self.play_controlled_showdown_with_auto_next()

        rendered = render_session_result(result)

        for expected in (
            "You calls — added 50, street total 50",
            "Bob [10s 5s] — High Card; gross 0, invested 100, uncalled 0, net -100",
            "You [Ah Ad] — One Pair; gross 205, invested 100, uncalled 0, net +105",
            "Pot award: You +15",
            "Pot award: You +190",
            "Stacks: You 205 | Alice 95 | Bob 0",
            "Eliminated: Bob",
            "Alice raises to 35 — added 30, street total 35",
            "New hand started: Hand 2",
            "Current hand: 2 — Preflop",
            "Your cards:",
            "Pot: 45",
            "Current stacks: You 195 | Alice 60 | Bob 0",
            "Legal actions: fold, call, raise, all_in",
        ):
            self.assertIn(expected, rendered)
        self.assertLess(rendered.index("You calls"), rendered.index("Showdown: Bob"))
        self.assertLess(rendered.index("Showdown: You"), rendered.index("Pot award"))
        self.assertLess(rendered.index("Stacks:"), rendered.index("New hand started"))
        new_hand_count = result.public_state["hand_count"]
        current_hand_events = [
            event for event in result.actions_since_cursor
            if event["hand_count"] == new_hand_count
        ]
        self.assertTrue(current_hand_events)
        first_current_event = current_hand_events[0]
        self.assertLess(
            rendered.index(f"New hand started: Hand {new_hand_count}"),
            rendered.index(
                f"#{first_current_event['event_id']} [Hand {new_hand_count}]"
            ),
        )
        old_hand_events = [
            event for event in result.actions_since_cursor
            if event["hand_count"] < new_hand_count
        ]
        self.assertLess(
            rendered.index(
                f"#{old_hand_events[-1]['event_id']} "
                f"[Hand {old_hand_events[-1]['hand_count']}]"
            ),
            rendered.index(f"New hand started: Hand {new_hand_count}"),
        )
        self.assertLess(rendered.index("New hand started"), rendered.index("Current hand:"))

    def test_real_fold_auto_next_renders_every_event_and_only_showdown_cards(self):
        """Catches fold continuation hiding actions or revealing folded players."""
        engine = self.make_engine(
            ("You", "Alice", "Bob", "Casey"),
            seed=1,
            dealer_button=1,
            suffix="fold",
        )
        first_hand_cards = {
            player["name"]: list(player["hole_cards"])
            for player in engine.state["players"]
        }
        result = PokerSession(engine, viewer="You").act("fold", cursor=0)

        rendered = render_session_result(result.to_dict())

        rendered_ids = [
            int(line.split()[0][1:])
            for line in rendered.splitlines()
            if line.startswith("#") and line.split()[0][1:].isdigit()
        ]
        self.assertEqual(
            rendered_ids,
            [event["event_id"] for event in result.actions_since_cursor],
        )
        revealed = {
            event["player"]
            for event in result.actions_since_cursor
            if event["type"] == "showdown_player" and event["hand_count"] == 1
        }
        self.assertEqual(revealed, {"Bob", "Casey"})
        for player, cards in first_hand_cards.items():
            with self.subTest(player=player):
                if player in revealed:
                    self.assertIn(" ".join(cards), rendered)
                else:
                    self.assertNotIn(" ".join(cards), rendered)
        self.assertIn("Hand finished", rendered)
        self.assertIn("New hand started: Hand 2", rendered)

    def test_real_fold_win_never_renders_the_winners_unshown_cards(self):
        """Catches an all-others-folded settlement being mistaken for showdown."""
        engine = self.make_engine(suffix="fold-win")
        winner_cards = list(engine.player_by_name("Alice")["hole_cards"])

        result = PokerSession(engine, viewer="You").act("fold", cursor=0)
        rendered = render_session_result(result)

        first_hand_events = [
            event for event in result.actions_since_cursor
            if event["hand_count"] == 1
        ]
        self.assertFalse(any(
            event["type"] == "showdown_player" for event in first_hand_events
        ))
        self.assertNotIn("Showdown:", rendered)
        self.assertNotIn(" ".join(winner_cards), rendered)

    def test_real_uncalled_return_and_side_pot_awards_are_each_auditable(self):
        """Catches side-pot settlement being collapsed into one unexplained payout."""
        engine = self.make_engine(("You", "Alice", "Bob"), suffix="side-pot")
        self.configure_real_side_pot_showdown(engine)
        result = PokerSession(engine, viewer="You").show(cursor=0)

        rendered = render_session_result(result)

        self.assertIn("Uncalled return: You +200", rendered)
        award_events = [
            event for event in result.actions_since_cursor
            if event["type"] == "pot_award"
        ]
        self.assertEqual(rendered.count("Pot award:"), len(award_events))
        for event in award_events:
            self.assertIn(
                f"Pot award: {event['player']} +{event['amount']}", rendered
            )
            self.assertIn(f"remaining pot {event['pot_total']}", rendered)

    def test_stack_preference_suppresses_text_but_not_detached_packet(self):
        """Catches a display preference deleting audit stacks or being ignored."""
        engine = self.make_engine(suffix="hide-stacks")
        session = PokerSession(engine, viewer="You")
        session.configure({"auto_next_hand": False, "show_stacks_after_hand": False})
        result = session.act("fold", cursor=0)
        before = result.to_dict()

        rendered = render_session_result(result)

        self.assertNotIn("Stacks:", rendered)
        self.assertEqual(result.to_dict(), before)
        finished = next(
            event for event in before["actions_since_cursor"]
            if event["type"] == "hand_finished"
        )
        self.assertEqual(finished["end_stacks"], {"You": 995, "Alice": 1005})

    def test_real_tournament_finish_renders_elimination_and_winner(self):
        """Catches a terminal packet ending without saying who was eliminated or won."""
        engine = self.make_engine(start_chips=10, seed=1, suffix="tournament")
        result = PokerSession(engine, viewer="You").act("all in", cursor=0)

        rendered = render_session_result(result)

        self.assertIn("Eliminated: You", rendered)
        self.assertIn("Tournament winner: Alice", rendered)
        self.assertNotIn("New hand started", rendered)

    def test_error_packet_renders_only_public_error_and_legal_recovery(self):
        """Catches structured errors omitting recovery actions or leaking extra keys."""
        packet = make_session_result(
            ok=False,
            public_state={
                "schema_version": 2,
                "players": [{"name": "You", "chips": 990, "profile": "secret"}],
            },
            actions_since_cursor=(),
            legal_actions={
                "actions": ["fold", "call", "raise", "all_in"],
                "to_call": 10,
                "min_raise_to": 20,
                "max_raise_to": 990,
            },
            cursor=0,
            error={
                "code": "INVALID_ACTION",
                "message": "minimum raise-to is 20",
                "retryable": True,
                "internal": "private trace",
            },
        ).to_dict()

        rendered = render_session_result(packet)

        self.assertIn(
            "Error INVALID_ACTION: minimum raise-to is 20 (retryable: yes)",
            rendered,
        )
        self.assertIn("Legal actions: fold, call, raise, all_in", rendered)
        self.assertIn("to call 10", rendered)
        self.assertNotIn("private trace", rendered)
        self.assertNotIn("secret", rendered)

    def test_real_unraisable_legal_actions_never_render_none_as_a_raise_target(self):
        """Catches can_raise=false being narrated as a nonsensical raise-to None."""
        engine = self.make_engine(("You", "Alice", "Bob"), suffix="raise-closed")
        engine.state.update(
            current_player=0,
            current_round_highest_bet=110,
            last_raise_increment=60,
        )
        for player in engine.state["players"]:
            player.update(
                chips=900,
                current_bet=100,
                total_bet_in_hand=100,
                folded=False,
                all_in=False,
                has_acted=True,
                last_action_bet=100,
            )
        engine.state["initial_total_chips"] = engine.pot_total() + sum(
            player["chips"] for player in engine.state["players"]
        )
        result = PokerSession(engine, viewer="You").show(cursor=0)
        self.assertFalse(result.legal_actions["can_raise"])
        self.assertNotIn("raise", result.legal_actions["actions"])
        self.assertIsNone(result.legal_actions["min_raise_to"])

        rendered = render_session_result(result)

        self.assertIn("Legal actions: fold, call", rendered)
        self.assertNotIn("raise-to", rendered)
        self.assertNotIn("None", rendered)

    def test_real_short_stack_all_in_shows_its_target_without_a_raise_range(self):
        """Catches a legal short all-in lacking its real target or inventing a raise range."""
        engine = self.make_engine(("You", "Alice", "Bob"), suffix="short-all-in")
        engine.state.update(
            current_player=0,
            current_round_highest_bet=100,
            last_raise_increment=60,
        )
        stacks = {"You": (30, 100), "Alice": (900, 100), "Bob": (900, 100)}
        for player in engine.state["players"]:
            chips, current_bet = stacks[player["name"]]
            player.update(
                chips=chips,
                current_bet=current_bet,
                total_bet_in_hand=current_bet,
                folded=False,
                all_in=False,
                has_acted=False,
                last_action_bet=None,
            )
        engine.state["initial_total_chips"] = engine.pot_total() + sum(
            player["chips"] for player in engine.state["players"]
        )
        result = PokerSession(engine, viewer="You").show(cursor=0)
        self.assertEqual(result.legal_actions["actions"], ("fold", "check", "all_in"))
        self.assertFalse(result.legal_actions["can_raise"])
        self.assertEqual(result.legal_actions["max_raise_to"], 130)

        rendered = render_session_result(result.to_dict())

        self.assertIn("all-in target 130", rendered)
        self.assertNotIn("min raise-to", rendered)
        self.assertNotIn("max raise-to", rendered)

    def test_unknown_event_or_schema_version_gets_safe_explicit_placeholder(self):
        """Catches future public records being silently dropped or blindly rendered."""
        packet = make_session_result(
            public_state={"schema_version": 99},
            actions_since_cursor=(
                {
                    "event_id": 7,
                    "event_schema_version": 99,
                    "type": "action",
                    "profile": "do not reveal",
                },
                {
                    "event_id": 8,
                    "event_schema_version": 2,
                    "type": "future_public_event",
                    "deck": ["As"],
                },
            ),
            cursor=8,
            legal_actions=None,
        ).to_dict()

        rendered = render_session_result(packet)

        self.assertIn("#7 [Unsupported public event: type=action, version=99]", rendered)
        self.assertIn(
            "#8 [Unsupported public event: type=future_public_event, version=2]",
            rendered,
        )
        self.assertIn("[Unsupported public state schema version: 99]", rendered)
        self.assertNotIn("do not reveal", rendered)
        self.assertNotIn("As", rendered)

    def test_invalid_event_order_gap_duplicate_or_cursor_mismatch_is_rejected(self):
        """Catches a renderer presenting an incomplete or reordered audit slice as complete."""
        bad_event_lists = (
            ({"event_id": 2, "type": "elimination", "player": "A"},
             {"event_id": 1, "type": "elimination", "player": "B"}),
            ({"event_id": 1, "type": "elimination", "player": "A"},
             {"event_id": 1, "type": "elimination", "player": "B"}),
            ({"event_id": 1, "type": "elimination", "player": "A"},
             {"event_id": 3, "type": "elimination", "player": "B"}),
        )
        for events in bad_event_lists:
            with self.subTest(events=events):
                packet = make_session_result(
                    public_state={},
                    actions_since_cursor=events,
                    cursor=events[-1]["event_id"],
                    legal_actions=None,
                )
                with self.assertRaises(SessionRenderError):
                    render_session_result(packet)

        cursor_mismatch = make_session_result(
            public_state={},
            actions_since_cursor=(
                {"event_id": 4, "type": "elimination", "player": "A"},
            ),
            cursor=5,
            legal_actions=None,
        )
        with self.assertRaises(SessionRenderError):
            render_session_result(cursor_mismatch)

        reversed_hand_boundary = make_session_result(
            public_state={"schema_version": 2, "hand_count": 2},
            actions_since_cursor=(
                {
                    "event_id": 1,
                    "type": "elimination",
                    "hand_count": 2,
                    "player": "A",
                },
                {
                    "event_id": 2,
                    "type": "elimination",
                    "hand_count": 1,
                    "player": "B",
                },
            ),
            cursor=2,
            legal_actions=None,
        )
        with self.assertRaises(SessionRenderError):
            render_session_result(reversed_hand_boundary)

    def test_rendering_is_deterministic_and_does_not_mutate_result_or_engine(self):
        """Catches rendering consulting mutable engine state, RNG, or caller-owned data."""
        engine, result, _packets = self.play_controlled_showdown_with_auto_next()
        before_result = result.to_dict()
        before_state = copy.deepcopy(engine.state)
        before_file = engine.state_file.read_bytes()

        first = render_session_result(result)
        second = render_session_result(result.to_dict())

        self.assertEqual(first, second)
        self.assertEqual(result.to_dict(), before_result)
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine.state_file.read_bytes(), before_file)
