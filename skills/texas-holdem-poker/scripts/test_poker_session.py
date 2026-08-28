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
