import json
import io
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from poker_engine import PokerEngine


class TestSchemaV2(unittest.TestCase):
    def test_new_game_has_replay_and_session_metadata(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=19)
        self.assertEqual(engine.state["schema_version"], 2)
        self.assertEqual(engine.state["rng_seed"], 19)
        self.assertEqual(engine.state["initial_total_chips"], 3000)
        self.assertTrue(engine.state["game_id"])
        self.assertEqual(engine.state["event_log"], [])
        self.assertEqual(engine.state["hand_summaries"], [])
        self.assertEqual(engine.state["session_preferences"]["auto_next_hand"], True)

    def test_load_migrates_v1_without_changing_chip_total(self):
        old = {
            "players": [
                {"name": "You", "chips": 990, "current_bet": 10},
                {"name": "Alice", "chips": 995, "current_bet": 5},
            ],
            "pot": 0,
            "hand_count": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            engine = PokerEngine(state_file=path)
            engine.load_state()
        self.assertEqual(engine.state["schema_version"], 2)
        self.assertEqual(engine.state["initial_total_chips"], 2000)
        self.assertEqual(sum(p["chips"] + p["current_bet"] for p in engine.state["players"]), 2000)

    def test_load_partial_v1_state_supports_show_projection(self):
        old = {
            "players": [
                {"name": "You", "chips": 1000},
                {"name": "Alice", "chips": 1000},
            ],
            "pot": 0,
            "hand_count": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            engine = PokerEngine(state_file=path)
            engine.load_state()
            with redirect_stdout(io.StringIO()) as output:
                engine.print_state_json()

        public_state = json.loads(output.getvalue())["public"]
        self.assertEqual([p["name"] for p in public_state["players"]], ["You", "Alice"])
        self.assertEqual(sum(p["chips"] + p["current_bet"] for p in engine.state["players"]), 2000)


class TestPersistenceAndHistory(unittest.TestCase):
    def test_action_appends_complete_public_event(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=3)
        actor = engine.get_current_player_name()
        engine.process_action(actor, "call")
        event = engine.state["event_log"][-1]
        self.assertEqual(event["event_id"], 1)
        self.assertEqual(event["type"], "action")
        self.assertEqual(event["hand_count"], 1)
        self.assertEqual(event["player"], actor)
        self.assertIn("street", event)
        self.assertIn("amount_added", event)
        self.assertIn("street_total", event)
        self.assertIn("stack_after", event)
        self.assertIn("pot_total", event)
        self.assertIn("next_player", event)

    def test_invalid_saved_transition_keeps_original_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=4)
            engine.save_state()
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                engine.apply_and_save(lambda state: state["players"][0].update(chips=-1))
            self.assertEqual(path.read_bytes(), before)

    def test_invariant_rejects_duplicate_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=5)
        engine.state["players"][1]["hole_cards"][0] = engine.state["players"][0]["hole_cards"][0]
        with self.assertRaisesRegex(ValueError, "duplicate card"):
            engine.validate_invariants()

    def test_next_hand_archives_completed_hand_before_dealing(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=6)
        starting_stacks = dict(engine.state["hand_start_stacks"])
        engine.process_action(engine.get_current_player_name(), "fold")
        engine.process_action(engine.get_current_player_name(), "fold")
        self.assertEqual(engine.state["round"], "finished")

        engine.start_next_hand()

        summary = engine.state["hand_summaries"][-1]
        self.assertEqual(summary["hand_count"], 1)
        self.assertEqual(summary["start_stacks"], starting_stacks)
