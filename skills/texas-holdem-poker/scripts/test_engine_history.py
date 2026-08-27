import json
import random
import tempfile
import unittest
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
