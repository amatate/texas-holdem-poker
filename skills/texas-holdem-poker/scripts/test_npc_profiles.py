import json
import tempfile
import unittest
from pathlib import Path

from npc_profiles import NPCProfile, generate_profiles, profile_distance
from poker_engine import PokerEngine


class TestNPCProfiles(unittest.TestCase):
    def test_seeded_profiles_are_reproducible_and_distinct(self):
        first = generate_profiles(["Alice", "Bob", "Casey"], seed=101)
        second = generate_profiles(["Alice", "Bob", "Casey"], seed=101)

        self.assertEqual(first, second)
        names = list(first)
        self.assertTrue(all(
            profile_distance(first[left], first[right]) >= 0.20
            for index, left in enumerate(names)
            for right in names[index + 1:]
        ))

    def test_eight_player_table_has_seven_distinct_persistent_npc_profiles(self):
        npc_names = [
            "Alice", "Bob", "Casey", "Robin", "Drew", "Morgan", "Quinn",
        ]
        profiles = generate_profiles(npc_names, seed=106)

        self.assertEqual(set(profiles), set(npc_names))
        self.assertTrue(all(
            profile_distance(profiles[left], profiles[right]) >= 0.20
            for index, left in enumerate(npc_names)
            for right in npc_names[index + 1:]
        ))
        for profile in profiles.values():
            self.assertTrue(all(0.0 <= value <= 1.0 for value in profile.scalar_values()))
            self.assertAlmostEqual(sum(profile.size_preference), 1.0)

        with tempfile.TemporaryDirectory() as directory:
            engine = PokerEngine(state_file=Path(directory) / "state.json")
            engine.init_game(["You", *npc_names], rng_seed=106)

            self.assertTrue(all(
                field not in engine.player_by_name("You")
                for field in ("profile", "memory", "decision_traces")
            ))
            for name in npc_names:
                player = engine.player_by_name(name)
                self.assertEqual(player["profile"], profiles[name].to_dict())
                self.assertEqual(player["memory"], {})
                self.assertEqual(player["decision_traces"], [])

    def test_all_scalar_parameters_are_normalized(self):
        profiles = generate_profiles(["Alice", "Bob", "Casey"], seed=102)

        for profile in profiles.values():
            for value in profile.scalar_values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertAlmostEqual(sum(profile.size_preference), 1.0)

    def test_profiles_round_trip_through_json(self):
        profile = generate_profiles(["Alice"], seed=104)["Alice"]

        restored = NPCProfile.from_dict(json.loads(json.dumps(profile.to_dict())))

        self.assertEqual(restored, profile)
        self.assertIsInstance(restored.size_preference, tuple)

    def test_engine_persists_hidden_fields_only_for_npcs_across_hands(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=103)

        self.assertNotIn("profile", engine.player_by_name("You"))
        for name in ("Alice", "Bob"):
            player = engine.player_by_name(name)
            self.assertIn("profile", player)
            self.assertEqual(player["memory"], {})
            self.assertEqual(player["decision_traces"], [])

        before = engine.player_by_name("Alice")["profile"]
        while engine.state["round"] != "finished":
            engine.process_action(engine.get_current_player_name(), "fold")
        engine.start_next_hand()

        self.assertEqual(engine.player_by_name("Alice")["profile"], before)

    def test_loading_old_v2_state_adds_deterministic_npc_defaults(self):
        old_state = {
            "schema_version": 2,
            "game_id": "legacy-npc-state",
            "rng_seed": 105,
            "players": [
                {"name": "You", "chips": 1000},
                {"name": "Alice", "chips": 1000},
            ],
            "pot": 0,
            "hand_count": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(old_state), encoding="utf-8")
            engine = PokerEngine(state_file=path)
            engine.load_state()

        self.assertNotIn("profile", engine.player_by_name("You"))
        alice = engine.player_by_name("Alice")
        self.assertEqual(alice["profile"], generate_profiles(["Alice"], seed=105)["Alice"].to_dict())
        self.assertEqual(alice["memory"], {})
        self.assertEqual(alice["decision_traces"], [])
