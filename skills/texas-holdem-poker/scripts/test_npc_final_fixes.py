import copy
import json
import math
import random
import unittest
from dataclasses import replace
from unittest.mock import patch

from npc_memory import NPCMemory, OpponentStats, update_memory
from npc_profiles import NPCProfile
from npc_strategy import LegalActions, NPCObservation, action_weights, sample_raise_to
from poker_engine import InvalidStateError, PokerEngine
import state_views
from state_views import _position_for_player, _visible_hand_features, npc_observation


def make_profile(**overrides):
    values = {
        "preflop_initiative": 0.65,
        "preflop_reraise": 0.55,
        "preflop_calling": 0.45,
        "position_sensitivity": 0.70,
        "postflop_initiative": 0.60,
        "delayed_action": 0.30,
        "weak_hand_pressure": 0.22,
        "draw_aggression": 0.58,
        "pressure_resistance": 0.50,
        "size_preference": [0.35, 0.45, 0.20],
        "stack_pressure": 0.40,
        "adaptation_rate": 0.50,
        "volatility": 0.25,
    }
    values.update(overrides)
    return NPCProfile.from_dict(values)


def make_observation(**overrides):
    legal_values = {
        "actions": ("fold", "call", "raise", "all_in"),
        "to_call": 30,
        "min_raise_to": 90,
        "max_raise_to": 500,
        "pot_total": 75,
    }
    for key in tuple(legal_values):
        if key in overrides:
            legal_values[key] = overrides.pop(key)
    values = {
        "actor": "Alice",
        "hole_cards": ("Ah", "Qc"),
        "community_cards": (),
        "street": "preflop",
        "position": "cutoff",
        "public_players": (),
        "public_events": (),
        "stack": 500,
        "effective_stack": 500,
        "big_blind": 10,
        "hand_strength": 0.55,
        "draw_strength": 0.0,
        "had_initiative": False,
        "prior_raise_count": 1,
        "legal": LegalActions(**legal_values),
    }
    values.update(overrides)
    return NPCObservation(**values)


def action_event(event_id, player, amount, pot_total, *, action="raise"):
    return {
        "event_id": event_id,
        "type": "action",
        "hand_count": 1,
        "street": "preflop",
        "player": player,
        "action": action,
        "amount_added": amount,
        "street_total": amount,
        "stack_after": max(0, 1000 - amount),
        "pot_total": pot_total,
        "next_player": "Alice",
    }


class TestFinalFixPrivacy(unittest.TestCase):
    def test_npc_action_results_never_return_npc_hole_cards_or_strategy_data(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=801, dealer_button=1)
        alice_cards = tuple(engine.player_by_name("Alice")["hole_cards"])
        decision, counter = engine.choose_npc_action("Alice")

        success = engine.try_npc_action("Alice", decision, counter)

        self.assertTrue(success["ok"])
        success_payload = json.dumps(success, sort_keys=True)
        for card in alice_cards:
            self.assertNotIn(card, success_payload)
        for forbidden in ("profile", "memory", "decision_traces", "weights", "draw"):
            self.assertNotIn(forbidden, success_payload)

        other = PokerEngine()
        other.init_game(["You", "Alice", "Bob"], rng_seed=802, dealer_button=1)
        other_cards = tuple(other.player_by_name("Alice")["hole_cards"])
        rejected, stale_counter = other.choose_npc_action("Alice")
        error = other.try_npc_action("Alice", rejected, stale_counter + 1)
        self.assertFalse(error["ok"])
        error_payload = json.dumps(error, sort_keys=True)
        for card in other_cards:
            self.assertNotIn(card, error_payload)


class TestFinalFixVisibleFeatures(unittest.TestCase):
    def test_made_hand_categories_are_ordered_and_distinct(self):
        fixtures = {
            "pair": (("Ah", "Ad"), ("Kc", "7s", "2d")),
            "two_pair": (("Ah", "7h"), ("Ac", "7d", "2s")),
            "trips": (("Ah", "Ad"), ("Ac", "7d", "2s")),
            "straight": (("9h", "8s"), ("7c", "6d", "5c")),
            "flush": (("Ah", "9h"), ("7h", "4h", "2h")),
            "full_house": (("Ah", "Ad"), ("Ac", "7d", "7s")),
            "quads": (("Ah", "Ad"), ("Ac", "As", "7s")),
        }

        strengths = {
            name: _visible_hand_features(*cards)[0]
            for name, cards in fixtures.items()
        }

        self.assertTrue(all(
            strengths[left] < strengths[right]
            for left, right in zip(fixtures, tuple(fixtures)[1:])
        ))
        self.assertLess(strengths["pair"], 0.70)
        self.assertGreaterEqual(strengths["trips"], 0.70)

    def test_draws_require_an_unmade_draw_with_a_future_board_card(self):
        flush_draw = _visible_hand_features(
            ("Ah", "9h"), ("7h", "4h", "2c", "Kd")
        )
        river_flush_draw = _visible_hand_features(
            ("Ah", "9h"), ("7h", "4h", "2c", "Kd", "3s")
        )
        made_flush = _visible_hand_features(
            ("Ah", "9h"), ("7h", "4h", "2h")
        )
        straight_draw = _visible_hand_features(
            ("9h", "8s"), ("7c", "6d", "2c", "Kh")
        )
        made_straight = _visible_hand_features(
            ("9h", "8s"), ("7c", "6d", "5c")
        )

        self.assertGreater(flush_draw[1], 0.0)
        self.assertEqual(river_flush_draw[1], 0.0)
        self.assertEqual(made_flush[1], 0.0)
        self.assertGreater(straight_draw[1], 0.0)
        self.assertEqual(made_straight[1], 0.0)


class TestFinalFixPreflopSizing(unittest.TestCase):
    class ZeroRandom:
        def random(self):
            return 0.0

    def test_unopened_preflop_sizes_are_total_raise_to_big_blind_multiples(self):
        observation = make_observation(
            prior_raise_count=0,
            to_call=10,
            min_raise_to=20,
            max_raise_to=500,
            pot_total=15,
        )

        targets = [
            sample_raise_to(
                observation,
                make_profile(size_preference=preference),
                self.ZeroRandom(),
            )
            for preference in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ]

        self.assertEqual(targets, [25, 35, 50])

    def test_facing_raise_uses_distinct_raise_to_targets_from_price_and_pot(self):
        observation = make_observation(
            prior_raise_count=1,
            to_call=30,
            min_raise_to=90,
            max_raise_to=500,
            pot_total=75,
        )

        targets = [
            sample_raise_to(
                observation,
                make_profile(size_preference=preference),
                self.ZeroRandom(),
            )
            for preference in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ]

        self.assertEqual(targets, [93, 124, 156])


class TestFinalFixOpponentAdaptation(unittest.TestCase):
    def test_legacy_absolute_amount_memory_migrates_to_normalized_pressure(self):
        legacy = {
            "schema_version": 1,
            "players": {
                "You": {
                    "aggressive_actions": 2.0,
                    "aggressive_amount_total": 200.0,
                },
            },
            "adjustments": {},
            "last_processed_hand": 3,
        }

        restored = NPCMemory.from_dict(legacy)
        payload = restored.to_dict()

        self.assertEqual(payload["schema_version"], 2)
        self.assertAlmostEqual(
            restored.players["You"].aggressive_pressure_total, 1.0
        )
        self.assertNotIn("aggressive_amount_total", payload["players"]["You"])

    def test_equal_pot_ratio_pressure_is_scale_independent(self):
        small = update_memory(
            NPCMemory(), [action_event(1, "You", 10, 40)], observer="Alice"
        )
        large = update_memory(
            NPCMemory(), [action_event(1, "You", 100, 400)], observer="Alice"
        )

        self.assertAlmostEqual(
            small.players["You"].aggressive_pressure_total,
            large.players["You"].aggressive_pressure_total,
        )
        self.assertAlmostEqual(
            small.adjustments["pressure_resistance"],
            large.adjustments["pressure_resistance"],
        )

    def test_current_pressurer_selects_that_opponents_decayed_statistics(self):
        memory = NPCMemory(players={
            "You": OpponentStats(
                aggressive_actions=10.0,
                aggressive_pressure_total=20.0,
            ),
            "Bob": OpponentStats(
                aggressive_actions=10.0,
                aggressive_pressure_total=0.2,
            ),
        })
        profile = make_profile()
        you_pressure = make_observation(
            public_events=(action_event(1, "You", 90, 120),),
        )
        bob_pressure = replace(
            you_pressure,
            public_events=(action_event(1, "Bob", 5, 105),),
        )

        against_you = action_weights(you_pressure, profile, memory)
        against_bob = action_weights(bob_pressure, profile, memory)

        self.assertGreater(against_you["call"], against_bob["call"])

        diluted = NPCMemory(players={
            **memory.players,
            "Casey": OpponentStats(
                aggressive_actions=100.0,
                aggressive_pressure_total=1.0,
            ),
        })
        self.assertAlmostEqual(
            action_weights(you_pressure, profile, diluted)["call"],
            against_you["call"],
        )

        self_is_latest_aggressor = replace(
            you_pressure,
            public_events=(
                action_event(1, "You", 90, 120),
                action_event(2, "Bob", 30, 150, action="call"),
                action_event(3, "Alice", 120, 270),
            ),
        )
        self.assertAlmostEqual(
            action_weights(self_is_latest_aggressor, profile, memory)["call"],
            against_bob["call"],
        )


class TestFinalFixStateValidation(unittest.TestCase):
    def test_invariants_validate_every_npc_profile(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=803)
        engine.player_by_name("Bob")["profile"]["volatility"] = 2.0

        with self.assertRaisesRegex(InvalidStateError, "profile"):
            engine.validate_invariants()

    def test_human_hidden_npc_fields_are_rejected_but_migration_cleans_them(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=804)
        clean = copy.deepcopy(engine.state)
        human = engine.player_by_name("You")
        human["profile"] = copy.deepcopy(engine.player_by_name("Alice")["profile"])
        human["memory"] = {}
        human["decision_traces"] = []

        with self.assertRaisesRegex(InvalidStateError, "human.*hidden NPC fields"):
            engine.validate_invariants()

        legacy_human = next(player for player in clean["players"] if player["name"] == "You")
        legacy_human["profile"] = copy.deepcopy(
            next(player for player in clean["players"] if player["name"] == "Alice")["profile"]
        )
        legacy_human["memory"] = {}
        legacy_human["decision_traces"] = []
        migrated = engine.migrate_state(clean)
        migrated_human = next(
            player for player in migrated["players"] if player["name"] == "You"
        )
        self.assertTrue(all(
            key not in migrated_human
            for key in ("profile", "memory", "decision_traces")
        ))


class TestFinalFixObservationCostAndErrors(unittest.TestCase):
    def test_observation_projects_only_current_hand_events_from_long_history(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=805, dealer_button=1)
        current_hand = engine.state["hand_count"]
        old_events = [
            {
                "event_id": index + 1,
                "type": "street",
                "hand_count": 0,
                "street": "flop",
                "community_cards": ["2s", "3h", "4d"],
                "pot_total": 30,
                "next_player": "Alice",
            }
            for index in range(1000)
        ]
        current_events = [
            action_event(1001, "You", 10, 25, action="call"),
            action_event(1002, "Bob", 20, 45),
        ]
        for event in current_events:
            event["hand_count"] = current_hand
        engine.state["event_log"] = old_events + current_events

        original_project = state_views._project_fields
        with patch.object(
            state_views, "_project_fields", wraps=original_project
        ) as project:
            observation = npc_observation(
                engine.state, "Alice", engine.legal_actions("Alice")
            )

        self.assertEqual(
            [event["event_id"] for event in observation.public_events],
            [1001, 1002],
        )
        self.assertEqual(project.call_count, len(engine.state["players"]) + 2)

    def test_position_errors_are_explicit_state_errors_not_stop_iteration(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=806)
        for player in engine.state["players"]:
            player["eliminated"] = True

        with self.assertRaisesRegex(InvalidStateError, "live seat"):
            _position_for_player(engine.state, "Alice")

        other = PokerEngine()
        other.init_game(["You", "Alice", "Bob"], rng_seed=807)
        with self.assertRaisesRegex(InvalidStateError, "not a live player"):
            _position_for_player(other.state, "Missing")


if __name__ == "__main__":
    unittest.main()
