import json
import unittest

from poker_session import HumanAction, SessionInputError, SessionResult, parse_human_action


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
