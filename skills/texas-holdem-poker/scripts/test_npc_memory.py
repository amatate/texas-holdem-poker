import copy
import json
import random
import unittest

from npc_memory import (
    NPCMemory,
    OpponentStats,
    decay_memory,
    effective_parameter,
    update_memory,
)
from npc_profiles import NPCProfile, generate_profiles
from npc_strategy import LegalActions, NPCObservation, action_weights
from poker_engine import InvalidStateError, PokerEngine
from state_views import npc_observation, player_view, public_view


def action_event(event_id, player, action, *, street="preflop", amount=0):
    return {
        "event_id": event_id,
        "type": "action",
        "hand_count": 1,
        "street": street,
        "player": player,
        "action": action,
        "amount_added": amount,
        "street_total": amount,
        "stack_after": 1000 - amount,
        "pot_total": 30 + amount,
        "next_player": None,
    }


def weak_flop_observation():
    return NPCObservation(
        actor="Alice",
        hole_cards=("2h", "7c"),
        community_cards=("As", "Kd", "9h"),
        street="flop",
        position="button",
        public_players=(),
        public_events=(),
        stack=800,
        effective_stack=800,
        big_blind=10,
        hand_strength=0.20,
        draw_strength=0.0,
        had_initiative=False,
        prior_raise_count=0,
        legal=LegalActions(
            actions=("check", "raise", "all_in"),
            to_call=0,
            min_raise_to=40,
            max_raise_to=800,
            pot_total=100,
        ),
    )


class TestNPCMemory(unittest.TestCase):
    def test_public_events_update_opportunities_outcomes_and_smoothed_adjustments(self):
        events = [
            action_event(1, "You", "raise", amount=30),
            action_event(2, "Bob", "fold"),
            {
                "event_id": 3,
                "type": "showdown_player",
                "hand_count": 1,
                "player": "You",
                "hand_rank_name": "One Pair",
                "score_repr": "(1, [14, 13, 9, 7])",
            },
        ]

        memory = update_memory(NPCMemory(), events, observer="Alice")

        self.assertEqual(memory.players["You"].preflop_raise_opportunities, 1)
        self.assertEqual(memory.players["You"].preflop_raises, 1)
        self.assertEqual(memory.players["You"].revealed_showdowns, 1)
        self.assertEqual(memory.players["Bob"].fold_to_bet_opportunities, 1)
        self.assertEqual(memory.players["Bob"].folds_to_bet, 1)
        self.assertGreater(memory.adjustments["weak_hand_pressure"], 0.0)
        self.assertLess(memory.adjustments["weak_hand_pressure"], 0.30)

    def test_observer_never_learns_its_own_public_actions(self):
        events = [
            action_event(1, "Alice", "raise", amount=30),
            action_event(2, "You", "call", amount=30),
        ]

        memory = update_memory(NPCMemory(), events, observer="Alice")

        self.assertNotIn("Alice", memory.players)
        self.assertEqual(memory.players["You"].fold_to_bet_opportunities, 1)

    def test_memory_rejects_raw_state_and_any_private_event_field(self):
        with self.assertRaisesRegex(ValueError, "public event"):
            update_memory(NPCMemory(), {"players": [], "deck": ["As"]})

        private_event = action_event(1, "You", "raise", amount=30)
        private_event["hole_cards"] = ["As", "Ks"]
        for forbidden in (
            private_event,
            {"type": "action", "player": "You", "profile": {"volatility": 1}},
            {"type": "action", "player": "You", "decision_trace": {"draw": .2}},
            {"type": "action", "player": "You", "memory": {"Alice": {}}},
            {"type": "action", "player": "You", "deck": ["As"]},
        ):
            with self.subTest(forbidden=forbidden):
                with self.assertRaisesRegex(ValueError, "private|unsupported"):
                    update_memory(NPCMemory(), [forbidden], observer="Alice")

        wrong_chip_type = action_event(1, "You", "raise", amount=30)
        wrong_chip_type["amount_added"] = "30"
        with self.assertRaisesRegex(ValueError, "amount_added"):
            update_memory(NPCMemory(), [wrong_chip_type], observer="Alice")

    def test_memory_round_trips_json_and_empty_dict_migrates(self):
        memory = NPCMemory(
            players={"You": OpponentStats(preflop_raise_opportunities=4, preflop_raises=2)},
            adjustments={"weak_hand_pressure": 0.08},
            last_processed_hand=7,
        )

        restored = NPCMemory.from_dict(json.loads(json.dumps(memory.to_dict())))

        self.assertEqual(restored, memory)
        self.assertEqual(NPCMemory.from_dict({}), NPCMemory())

    def test_bad_memory_shape_is_a_clear_engine_state_error(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=501)
        engine.player_by_name("Alice")["memory"] = {"players": []}

        with self.assertRaisesRegex(InvalidStateError, "NPC memory is malformed"):
            engine.validate_invariants()

    def test_effective_values_clamp_every_parameter_to_base_relative_fifteen_percent(self):
        for key, base in (
            ("preflop_initiative", 0.40),
            ("preflop_reraise", 0.80),
            ("weak_hand_pressure", 0.05),
            ("volatility", 1.0),
        ):
            with self.subTest(key=key):
                high = NPCMemory(adjustments={key: 99.0})
                low = NPCMemory(adjustments={key: -99.0})
                self.assertAlmostEqual(
                    effective_parameter(base, key, high, adaptation_rate=.50),
                    min(1.0, base * 1.15),
                )
                self.assertAlmostEqual(
                    effective_parameter(base, key, low, adaptation_rate=.50),
                    max(0.0, base * .85),
                )

    def test_decay_reduces_adjustments_and_discards_negligible_values(self):
        original = NPCMemory(
            adjustments={"pressure_resistance": -.10, "preflop_reraise": 1e-7}
        )

        decayed = decay_memory(original, factor=.90)

        self.assertAlmostEqual(decayed.adjustments["pressure_resistance"], -.09)
        self.assertNotIn("preflop_reraise", decayed.adjustments)
        self.assertEqual(original.adjustments["pressure_resistance"], -.10)

    def test_action_weights_use_bounded_effective_values_without_mutating_profile(self):
        profile = generate_profiles(["Alice"], seed=502)["Alice"]
        before = profile.to_dict()
        observation = weak_flop_observation()
        baseline = action_weights(observation, profile, NPCMemory())
        adapted = action_weights(
            observation,
            profile,
            NPCMemory(adjustments={"weak_hand_pressure": 99.0}),
        )

        self.assertGreater(adapted["raise"], baseline["raise"])
        self.assertEqual(profile.to_dict(), before)


class TestNPCMemoryEngineIntegration(unittest.TestCase):
    def test_direct_showdown_completion_updates_memories_before_next_hand(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=505, dealer_button=1)
        hole_cards = {
            "You": ["As", "Ks"],
            "Alice": ["Qh", "Qc"],
            "Bob": ["2h", "2c"],
        }
        community = ["Qs", "Js", "10s", "3d", "4d"]
        used = set(community)
        for cards in hole_cards.values():
            used.update(cards)
        engine.state.update(
            round="showdown",
            current_player=-1,
            community_cards=community,
            pot=30,
        )
        engine.state["deck"] = [card for card in engine.state["deck"] if card not in used]
        for player in engine.state["players"]:
            player.update(
                hole_cards=hole_cards[player["name"]],
                chips=990,
                current_bet=0,
                total_bet_in_hand=10,
                folded=False,
                all_in=False,
            )

        engine.execute_showdown()

        for name in ("Alice", "Bob"):
            memory = NPCMemory.from_dict(engine.player_by_name(name)["memory"])
            self.assertEqual(memory.last_processed_hand, 1)
            self.assertNotIn(name, memory.players)
            self.assertEqual(
                set(memory.players), {other for other in ("You", "Alice", "Bob") if other != name}
            )
            self.assertTrue(all(stats.revealed_showdowns == 1 for stats in memory.players.values()))

    def test_completed_hand_updates_each_npc_from_public_opponents_exactly_once(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=503, dealer_button=1)
        before_deal_rng = engine.state["rng_counter"]
        before_strategy_rng = engine.state["strategy_rng_counter"]
        before_deck = list(engine.state["deck"])

        while engine.state["round"] != "finished":
            engine.process_action(engine.get_current_player_name(), "fold")

        alice_memory = NPCMemory.from_dict(engine.player_by_name("Alice")["memory"])
        bob_memory = NPCMemory.from_dict(engine.player_by_name("Bob")["memory"])
        self.assertEqual(alice_memory.last_processed_hand, 1)
        self.assertEqual(bob_memory.last_processed_hand, 1)
        self.assertNotIn("Alice", alice_memory.players)
        self.assertNotIn("Bob", bob_memory.players)
        self.assertEqual(engine.state["rng_counter"], before_deal_rng)
        self.assertEqual(engine.state["strategy_rng_counter"], before_strategy_rng)
        self.assertEqual(engine.state["deck"], before_deck)

        once = {
            name: copy.deepcopy(engine.player_by_name(name)["memory"])
            for name in ("Alice", "Bob")
        }
        engine.archive_hand_summary()
        engine.archive_hand_summary()
        engine._record_completed_hand_lifecycle()
        engine._record_completed_hand_lifecycle()
        engine.state["tournament_finished"] = True
        engine._record_completed_hand_lifecycle()

        self.assertEqual(
            {name: engine.player_by_name(name)["memory"] for name in ("Alice", "Bob")},
            once,
        )

    def test_public_player_event_and_observation_surfaces_never_expose_memory(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=504, dealer_button=1)
        while engine.state["round"] != "finished":
            engine.process_action(engine.get_current_player_name(), "fold")

        payloads = [
            json.dumps(public_view(engine.state), sort_keys=True),
            json.dumps(player_view(engine.state, "You"), sort_keys=True),
            json.dumps(engine.state["event_log"], sort_keys=True),
        ]
        for payload in payloads:
            self.assertNotIn("memory", payload)
            self.assertNotIn("adjustments", payload)
            self.assertNotIn("preflop_raise_opportunities", payload)

        engine.start_next_hand()
        actor = engine.get_current_player_name()
        if actor == "You":
            engine.process_action("You", "call")
            actor = engine.get_current_player_name()
        observation = npc_observation(engine.state, actor, engine.legal_actions(actor))
        observation_payload = json.dumps(observation.to_dict(), sort_keys=True)
        self.assertNotIn("memory", observation_payload)
        self.assertNotIn("adjustments", observation_payload)


if __name__ == "__main__":
    unittest.main()
