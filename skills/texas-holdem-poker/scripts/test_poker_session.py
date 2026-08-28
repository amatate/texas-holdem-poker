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
