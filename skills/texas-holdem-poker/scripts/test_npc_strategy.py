import copy
import hashlib
import json
import random
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from npc_profiles import NPCProfile
from npc_strategy import (
    LegalActions,
    NPCDecision,
    NPCObservation,
    action_weights,
    build_context,
    choose_action,
    normalize_weights,
    sample_raise_to,
    sample_weighted,
)
from poker_engine import InvalidStateError, PokerEngine
from state_views import _position_for_player, npc_observation, player_view, public_view


def make_observation(**overrides):
    legal_values = {
        "actions": ("fold", "check", "raise", "all_in"),
        "to_call": 0,
        "min_raise_to": 40,
        "max_raise_to": 600,
        "pot_total": 60,
    }
    for key in tuple(legal_values):
        if key in overrides:
            legal_values[key] = overrides.pop(key)
    values = {
        "actor": "Alice",
        "hole_cards": ("Ah", "7h"),
        "community_cards": (),
        "street": "preflop",
        "position": "cutoff",
        "public_players": (),
        "public_events": (),
        "stack": 600,
        "effective_stack": 600,
        "big_blind": 10,
        "hand_strength": 0.45,
        "draw_strength": 0.10,
        "had_initiative": False,
        "prior_raise_count": 0,
        "legal": LegalActions(**legal_values),
    }
    values.update(overrides)
    return NPCObservation(**values)


def make_profile():
    return NPCProfile.from_dict({
        "preflop_initiative": 0.65,
        "preflop_reraise": 0.35,
        "preflop_calling": 0.45,
        "position_sensitivity": 0.70,
        "postflop_initiative": 0.60,
        "delayed_action": 0.30,
        "weak_hand_pressure": 0.22,
        "draw_aggression": 0.58,
        "pressure_resistance": 0.50,
        "size_preference": [0.35, 0.45, 0.20],
        "stack_pressure": 0.40,
        "adaptation_rate": 0.10,
        "volatility": 0.25,
    })


class TestNPCObservation(unittest.TestCase):
    def setUp(self):
        self.engine = PokerEngine()
        self.engine.init_game(["You", "Alice", "Bob"], rng_seed=111)

    def test_observation_contains_only_actor_hole_cards(self):
        observation = npc_observation(
            self.engine.state,
            "Alice",
            self.engine.legal_actions("Alice"),
        )

        payload = json.dumps(observation.to_dict(), sort_keys=True)
        self.assertIn(self.engine.player_by_name("Alice")["hole_cards"][0], payload)
        self.assertNotIn(self.engine.player_by_name("Bob")["hole_cards"][0], payload)
        self.assertNotIn("deck", payload)
        self.assertNotIn("profile", payload)
        self.assertNotIn("memory", payload)
        self.assertNotIn("decision_trace", payload)

    def test_observation_uses_current_hand_public_events_only(self):
        old_event = {
            "event_id": 1,
            "type": "action",
            "hand_count": self.engine.state["hand_count"] - 1,
            "street": "river",
            "player": "You",
            "action": "raise",
            "amount_added": 20,
            "street_total": 20,
            "stack_after": 980,
            "pot_total": 30,
            "next_player": "Alice",
        }
        current_event = dict(old_event, event_id=2, hand_count=self.engine.state["hand_count"])
        self.engine.state["event_log"] = [old_event, current_event]

        observation = npc_observation(
            self.engine.state,
            "Alice",
            self.engine.legal_actions("Alice"),
        )

        self.assertEqual(observation.public_events, (current_event,))

    def test_hidden_cards_and_deck_do_not_affect_derived_features(self):
        original = npc_observation(
            self.engine.state,
            "Alice",
            self.engine.legal_actions("Alice"),
        )
        self.engine.player_by_name("Bob")["hole_cards"] = ["2s", "3s"]
        self.engine.state["deck"] = list(reversed(self.engine.state["deck"]))

        changed = npc_observation(
            self.engine.state,
            "Alice",
            self.engine.legal_actions("Alice"),
        )

        self.assertEqual(
            (changed.hand_strength, changed.draw_strength),
            (original.hand_strength, original.draw_strength),
        )

    def test_observation_and_context_are_immutable(self):
        observation = make_observation()
        context = build_context(observation)

        with self.assertRaises(FrozenInstanceError):
            observation.stack = 1
        with self.assertRaises(FrozenInstanceError):
            context.pot_odds = 1.0

    def test_nested_public_rows_are_immutable_and_to_dict_is_detached(self):
        self.engine.state["event_log"] = [{
            "event_id": 1,
            "type": "street",
            "hand_count": self.engine.state["hand_count"],
            "street": "flop",
            "community_cards": ["2s", "3h", "4d"],
            "pot_total": 30,
            "next_player": "Alice",
        }]
        before_chips = self.engine.player_by_name("Alice")["chips"]
        before_cards = list(self.engine.state["event_log"][0]["community_cards"])
        observation = npc_observation(
            self.engine.state,
            "Alice",
            self.engine.legal_actions("Alice"),
        )

        with self.assertRaises(TypeError):
            observation.public_players[1]["chips"] = -1
        with self.assertRaises(TypeError):
            observation.public_events[0]["community_cards"][0] = "As"

        payload = observation.to_dict()
        payload["public_players"][1]["chips"] = -1
        payload["public_events"][0]["community_cards"][0] = "As"
        self.assertEqual(self.engine.player_by_name("Alice")["chips"], before_chips)
        self.assertEqual(self.engine.state["event_log"][0]["community_cards"], before_cards)
        self.assertNotEqual(payload["public_players"][1]["chips"], observation.public_players[1]["chips"])
        self.assertNotEqual(
            payload["public_events"][0]["community_cards"][0],
            observation.public_events[0]["community_cards"][0],
        )

    def test_positions_use_the_live_seat_ring_for_heads_up_and_eliminations(self):
        heads_up = PokerEngine()
        heads_up.init_game(["You", "Alice"], rng_seed=114)
        heads_up.state["dealer_button"] = 1
        heads_up.state["small_blind_index"] = 1
        heads_up.state["big_blind_index"] = 0
        self.assertEqual(_position_for_player(heads_up.state, "Alice"), "button")
        self.assertEqual(_position_for_player(heads_up.state, "You"), "big_blind")

        ring = PokerEngine()
        ring.init_game(["You", "Alice", "Bob", "Casey", "Drew", "Evan"], rng_seed=115)
        ring.state["dealer_button"] = 0
        ring.player_by_name("Alice")["eliminated"] = True
        self.assertEqual(_position_for_player(ring.state, "You"), "button")
        self.assertEqual(_position_for_player(ring.state, "Bob"), "small_blind")
        self.assertEqual(_position_for_player(ring.state, "Casey"), "big_blind")
        self.assertEqual(_position_for_player(ring.state, "Drew"), "utg")
        self.assertEqual(_position_for_player(ring.state, "Evan"), "cutoff")

    def test_context_derives_position_stack_and_price(self):
        observation = make_observation(
            street="flop",
            position="button",
            pot_total=120,
            to_call=30,
            stack=600,
            effective_stack=450,
            hand_strength=0.55,
            draw_strength=0.40,
        )

        context = build_context(observation)

        self.assertEqual(context.position_score, 1.0)
        self.assertAlmostEqual(context.pot_odds, 30 / 150)
        self.assertAlmostEqual(context.effective_stack_bb, 45.0)

    def test_context_has_stable_zero_guards_and_engine_position_labels(self):
        observation = make_observation(
            position="small_blind",
            pot_total=0,
            to_call=0,
            effective_stack=0,
            big_blind=0,
        )

        context = build_context(observation)

        self.assertEqual(context.position_score, 0.0)
        self.assertEqual(context.pot_odds, 0.0)
        self.assertEqual(context.effective_stack_bb, 0.0)

    def test_only_the_most_recent_aggressive_actor_has_initiative(self):
        hand_count = self.engine.state["hand_count"]
        common = {
            "type": "action",
            "hand_count": hand_count,
            "street": "preflop",
            "amount_added": 30,
            "street_total": 40,
            "stack_after": 960,
            "pot_total": 55,
            "next_player": "Bob",
        }
        self.engine.state["event_log"] = [
            dict(common, event_id=1, player="Alice", action="raise"),
            dict(
                common,
                event_id=2,
                player="Bob",
                action="all_in_raise",
                amount_added=120,
                street_total=130,
                stack_after=870,
                pot_total=175,
                next_player="You",
            ),
        ]

        alice = npc_observation(
            self.engine.state, "Alice", self.engine.legal_actions("Alice")
        )
        bob = npc_observation(
            self.engine.state, "Bob", self.engine.legal_actions("Bob")
        )

        self.assertFalse(alice.had_initiative)
        self.assertTrue(bob.had_initiative)


class TestMixedStrategy(unittest.TestCase):
    def setUp(self):
        self.profile = make_profile()

    def test_weights_include_only_legal_actions_in_stable_order(self):
        observation = make_observation(actions=("all_in", "fold", "call"), to_call=20)

        weights = action_weights(observation, self.profile, {})

        self.assertEqual(tuple(weights), ("fold", "call", "all_in"))
        self.assertTrue(all(value >= 0.0 for value in weights.values()))

    def test_free_check_makes_fold_dominated_for_every_seed(self):
        observation = make_observation(
            actions=("fold", "check", "raise", "all_in"), to_call=0
        )

        weights = action_weights(observation, self.profile, {})
        seen = {
            choose_action(observation, self.profile, {}, random.Random(seed)).action
            for seed in range(1000)
        }

        self.assertNotIn("fold", weights)
        self.assertNotIn("fold", seen)

    def test_decision_is_legal_and_seed_reproducible(self):
        observation = make_observation(
            actions=("fold", "call", "raise", "all_in"), to_call=20
        )

        left = choose_action(observation, self.profile, {}, random.Random(77))
        right = choose_action(observation, self.profile, {}, random.Random(77))

        self.assertEqual(left, right)
        self.assertIn(left.action, observation.legal.actions)
        if left.action == "raise":
            self.assertIsInstance(left.amount, int)
            self.assertGreaterEqual(left.amount, observation.legal.min_raise_to)
            self.assertLess(left.amount, observation.legal.max_raise_to)
        else:
            self.assertIsNone(left.amount)

    def test_same_strength_has_action_probability_overlap(self):
        observation = make_observation(hand_strength=0.45, draw_strength=0.15)

        seen = {
            choose_action(observation, self.profile, {}, random.Random(seed)).action
            for seed in range(200)
        }

        self.assertGreaterEqual(len(seen), 2)

    def test_late_position_increases_unopened_preflop_raise_weight(self):
        early = make_observation(street="preflop", position="utg", prior_raise_count=0)
        late = make_observation(street="preflop", position="button", prior_raise_count=0)

        self.assertGreater(
            action_weights(late, self.profile, {})["raise"],
            action_weights(early, self.profile, {})["raise"],
        )

    def test_postflop_initiative_increases_continuation_pressure(self):
        passive = make_observation(street="flop", had_initiative=False)
        initiative = make_observation(street="flop", had_initiative=True)

        self.assertGreater(
            action_weights(initiative, self.profile, {})["raise"],
            action_weights(passive, self.profile, {})["raise"],
        )

    def test_strong_hands_can_slow_play_and_draws_can_apply_pressure(self):
        strong = make_observation(
            street="turn", hand_strength=0.90, draw_strength=0.0,
            actions=("check", "raise"),
        )
        weak = make_observation(
            street="turn", hand_strength=0.18, draw_strength=0.0,
            actions=("check", "raise"),
        )
        drawing = make_observation(
            street="turn", hand_strength=0.18, draw_strength=0.80,
            actions=("check", "raise"),
        )

        strong_weights = action_weights(strong, self.profile, {})
        weak_weights = action_weights(weak, self.profile, {})
        drawing_weights = action_weights(drawing, self.profile, {})
        self.assertGreater(strong_weights["check"], 0.0)
        self.assertGreater(weak_weights["raise"], 0.0)
        self.assertGreater(drawing_weights["raise"], weak_weights["raise"])

    def test_normalization_rejects_an_empty_distribution(self):
        with self.assertRaisesRegex(ValueError, "no legal action weight"):
            normalize_weights({"fold": 0.0, "call": -1.0})

    def test_weighted_sampling_uses_mapping_order_at_boundaries(self):
        class FixedRandom:
            def random(self):
                return 0.25

        action, draw = sample_weighted(
            {"fold": 0.25, "call": 0.25, "raise": 0.50}, FixedRandom()
        )

        self.assertEqual((action, draw), ("fold", 0.25))


class TestBetSizing(unittest.TestCase):
    def setUp(self):
        self.profile = make_profile()

    def test_raise_target_is_an_integer_inside_engine_bounds(self):
        observation = make_observation(
            street="flop",
            pot_total=200,
            min_raise_to=120,
            max_raise_to=700,
            actions=("fold", "call", "raise", "all_in"),
        )

        target = sample_raise_to(observation, self.profile, random.Random(88))

        self.assertIsInstance(target, int)
        self.assertGreaterEqual(target, 120)
        self.assertLessEqual(target, 700)

    def test_preflop_uses_blind_multiples_while_postflop_uses_pot_fractions(self):
        class ZeroRandom:
            def random(self):
                return 0.0

        small_sizes = replace(self.profile, size_preference=(1.0, 0.0, 0.0))
        preflop = make_observation(
            street="preflop", big_blind=10, pot_total=999,
            min_raise_to=20, max_raise_to=500,
        )
        postflop = make_observation(
            street="flop", big_blind=10, pot_total=100,
            min_raise_to=20, max_raise_to=500,
        )

        self.assertEqual(sample_raise_to(preflop, small_sizes, ZeroRandom()), 25)
        self.assertEqual(sample_raise_to(postflop, small_sizes, ZeroRandom()), 35)

    def test_large_size_profile_chooses_larger_average_postflop_target(self):
        small = replace(self.profile, size_preference=(0.80, 0.15, 0.05))
        large = replace(self.profile, size_preference=(0.05, 0.15, 0.80))
        observation = make_observation(
            street="flop", pot_total=200, min_raise_to=100, max_raise_to=900,
        )

        small_mean = sum(
            sample_raise_to(observation, small, random.Random(seed))
            for seed in range(500)
        ) / 500
        large_mean = sum(
            sample_raise_to(observation, large, random.Random(seed))
            for seed in range(500)
        ) / 500

        self.assertGreater(large_mean, small_mean + 80)

    def test_clamped_raise_becomes_dedicated_all_in_with_private_sizing_trace(self):
        observation = make_observation(
            actions=("raise", "all_in"),
            street="flop", pot_total=1_000, stack=50, effective_stack=50,
            min_raise_to=40, max_raise_to=50,
        )

        decision = choose_action(
            observation,
            replace(self.profile, size_preference=(0.0, 0.0, 1.0)),
            {},
            random.Random(1),
        )

        self.assertEqual((decision.action, decision.amount), ("all_in", None))
        self.assertEqual(decision.private_trace["sizing"]["bucket"], 1.10)
        self.assertGreater(decision.private_trace["sizing"]["unclamped_target"], 50)
        self.assertEqual(decision.private_trace["sizing"]["final_target"], 50)
        self.assertEqual(decision.private_trace["sizing"]["conversion"], "clamped_to_all_in")


class TestEngineNPCStrategy(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.state_path = Path(self.temporary_directory.name) / "game.json"
        self.engine = PokerEngine(self.state_path)
        self.engine.init_game(
            ["You", "Alice", "Bob"], rng_seed=131, dealer_button=1
        )
        self.assertEqual(self.engine.get_current_player_name(), "Alice")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_engine_strategy_stream_replays_from_sha256_without_touching_deals(self):
        before_deal_counter = self.engine.state["rng_counter"]
        expected_counter = self.engine.state["strategy_rng_counter"]
        digest = hashlib.sha256(
            (
                f"{self.engine.state['game_id']}:"
                f"{self.engine.state['rng_seed']}:{expected_counter}"
            ).encode("utf-8")
        ).digest()
        observation = npc_observation(
            self.engine.state, "Alice", self.engine.legal_actions("Alice")
        )
        expected = choose_action(
            observation,
            NPCProfile.from_dict(self.engine.player_by_name("Alice")["profile"]),
            self.engine.player_by_name("Alice")["memory"],
            random.Random(int.from_bytes(digest, "big")),
        )

        decision, counter = self.engine.choose_npc_action("Alice")
        replay, replay_counter = self.engine.choose_npc_action("Alice")

        self.assertEqual((decision, counter), (expected, expected_counter))
        self.assertEqual((replay, replay_counter), (decision, counter))
        self.assertEqual(self.engine.state["rng_counter"], before_deal_counter)
        self.assertEqual(self.engine.state["strategy_rng_counter"], expected_counter)

    def test_success_atomically_applies_action_trace_and_one_counter_step(self):
        sampled, counter = self.engine.choose_npc_action("Alice")
        decision = replace(sampled, action="all_in", amount=None)
        before_deal_counter = self.engine.state["rng_counter"]

        result = self.engine.try_npc_action("Alice", decision, counter)

        self.assertTrue(result["ok"])
        self.assertEqual(self.engine.state["strategy_rng_counter"], counter + 1)
        self.assertEqual(self.engine.state["rng_counter"], before_deal_counter)
        public_action = next(
            event for event in self.engine.state["event_log"]
            if event["type"] == "action" and event["player"] == "Alice"
        )
        traces = self.engine.player_by_name("Alice")["decision_traces"]
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["player"], public_action["player"])
        self.assertEqual(traces[0]["hand_count"], public_action["hand_count"])
        self.assertEqual(traces[0]["street"], public_action["street"])
        self.assertEqual(traces[0]["action"], public_action["action"])
        self.assertEqual(traces[0]["amount"], public_action["amount_added"])
        self.assertEqual(traces[0]["strategy_rng_counter"], counter)
        self.assertEqual(traces[0]["weights"], decision.private_trace["weights"])
        self.assertEqual(traces[0]["draw"], decision.private_trace["draw"])
        self.assertEqual(public_action["action"], "all_in_raise")

    def test_capped_size_trace_replays_sampled_raise_and_keeps_public_all_in_trusted(self):
        class ExactDraw:
            def __init__(self, value):
                self.value = value

            def random(self):
                return self.value

        alice = self.engine.player_by_name("Alice")
        bob = self.engine.player_by_name("Bob")
        alice["chips"] = 50
        bob["chips"] += 950
        profile = replace(
            NPCProfile.from_dict(alice["profile"]),
            size_preference=(0.0, 0.0, 1.0),
        )
        alice["profile"] = profile.to_dict()
        observation = npc_observation(
            self.engine.state, "Alice", self.engine.legal_actions("Alice")
        )
        decision = choose_action(observation, profile, {}, random.Random(2))
        action_trace = decision.private_trace
        sizing = action_trace["sizing"]

        replayed_action, replayed_draw = sample_weighted(
            action_trace["weights"], ExactDraw(action_trace["draw"])
        )
        replayed_bucket, replayed_size_draw = sample_weighted(
            {5.0: 1.0}, ExactDraw(sizing["draw"])
        )

        self.assertEqual((replayed_action, replayed_draw), ("raise", action_trace["draw"]))
        self.assertEqual(action_trace["sampled_action"], "raise")
        self.assertEqual((replayed_bucket, replayed_size_draw), (5.0, sizing["draw"]))
        self.assertEqual((sizing["unclamped_target"], sizing["final_target"]), (60, 50))
        self.assertEqual(sizing["conversion"], "clamped_to_all_in")
        self.assertEqual((decision.action, decision.amount), ("all_in", None))
        self.assertEqual(action_trace["final_decision_action"], "all_in")

        result = self.engine.try_npc_action(
            "Alice", decision, self.engine.state["strategy_rng_counter"]
        )
        self.assertTrue(result["ok"])
        public_action = next(
            event for event in self.engine.state["event_log"]
            if event["type"] == "action" and event["player"] == "Alice"
        )
        stored_trace = self.engine.player_by_name("Alice")["decision_traces"][-1]
        self.assertEqual(public_action["action"], "all_in_raise")
        self.assertEqual(stored_trace["action"], public_action["action"])
        self.assertEqual(stored_trace["sampled_action"], "raise")
        self.assertEqual(stored_trace["final_decision_action"], "all_in")

    def test_private_trace_cannot_override_trusted_audit_envelope(self):
        decision, counter = self.engine.choose_npc_action("Alice")
        forged = NPCDecision(
            decision.action,
            decision.amount,
            {
                **decision.private_trace,
                "player": "You",
                "hand_count": -1,
                "street": "river",
                "action": "fold",
                "amount": 999999,
                "counter": -1,
            },
        )
        before_state = copy.deepcopy(self.engine.state)
        before_file = self.state_path.read_bytes()

        result = self.engine.try_npc_action("Alice", forged, counter)

        self.assertFalse(result["ok"])
        self.assertEqual(self.engine.state, before_state)
        self.assertEqual(self.state_path.read_bytes(), before_file)

    def test_stale_counter_rejection_changes_neither_memory_nor_file(self):
        decision, counter = self.engine.choose_npc_action("Alice")
        before_state = copy.deepcopy(self.engine.state)
        before_file = self.state_path.read_bytes()

        result = self.engine.try_npc_action("Alice", decision, counter + 1)

        self.assertFalse(result["ok"])
        self.assertEqual(self.engine.state, before_state)
        self.assertEqual(self.state_path.read_bytes(), before_file)

    def test_illegal_or_non_npc_decision_is_rejected_without_consuming_counter(self):
        counter = self.engine.state["strategy_rng_counter"]
        illegal = NPCDecision("dance", None, {"weights": {"dance": 1.0}, "draw": 0.2})
        before = copy.deepcopy(self.engine.state)

        illegal_result = self.engine.try_npc_action("Alice", illegal, counter)
        human_result = self.engine.try_npc_action("You", illegal, counter)

        self.assertFalse(illegal_result["ok"])
        self.assertFalse(human_result["ok"])
        self.assertEqual(self.engine.state, before)

    def test_external_weights_must_cover_strategy_set_and_select_positive_weight(self):
        decision, counter = self.engine.choose_npc_action("Alice")
        weights = decision.private_trace["weights"]
        omitted = next(action for action in weights if action != decision.action)
        incomplete_weights = dict(weights)
        incomplete_weights[decision.action] += incomplete_weights.pop(omitted)
        incomplete = replace(
            decision,
            private_trace={**decision.private_trace, "weights": incomplete_weights},
        )

        zero_selected_weights = dict(weights)
        recipient = next(action for action in weights if action != decision.action)
        zero_selected_weights[recipient] += zero_selected_weights[decision.action]
        zero_selected_weights[decision.action] = 0.0
        zero_selected = replace(
            decision,
            private_trace={**decision.private_trace, "weights": zero_selected_weights},
        )

        non_finite_weights = dict(weights)
        non_finite_weights[decision.action] = float("nan")
        non_finite = replace(
            decision,
            private_trace={**decision.private_trace, "weights": non_finite_weights},
        )

        for invalid in (incomplete, zero_selected, non_finite):
            with self.subTest(weights=invalid.private_trace["weights"]):
                before = copy.deepcopy(self.engine.state)
                result = self.engine.try_npc_action("Alice", invalid, counter)
                self.assertFalse(result["ok"])
                self.assertEqual(self.engine.state, before)

    def test_persistence_failure_rolls_back_action_trace_and_counter(self):
        decision, counter = self.engine.choose_npc_action("Alice")
        before_state = copy.deepcopy(self.engine.state)
        before_file = self.state_path.read_bytes()

        with patch.object(
            self.engine, "save_state_atomic", side_effect=OSError("disk unavailable")
        ):
            result = self.engine.try_npc_action("Alice", decision, counter)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "PERSISTENCE_ERROR")
        self.assertEqual(self.engine.state, before_state)
        self.assertEqual(self.state_path.read_bytes(), before_file)

    def test_private_strategy_data_never_appears_in_public_surfaces(self):
        decision, counter = self.engine.choose_npc_action("Alice")
        result = self.engine.try_npc_action("Alice", decision, counter)
        self.assertTrue(result["ok"])

        public_payload = json.dumps(public_view(self.engine.state), sort_keys=True)
        player_payload = json.dumps(player_view(self.engine.state, "You"), sort_keys=True)
        events_payload = json.dumps(self.engine.state["event_log"], sort_keys=True)
        for payload in (public_payload, player_payload, events_payload):
            for forbidden in (
                "profile", "memory", "weights", "draw", "decision_trace",
                "strategy_rng_counter", "sizing", "unclamped_target",
                "final_target", "clamped_to_all_in", "sampled_action",
                "final_decision_action",
            ):
                self.assertNotIn(forbidden, payload)

    def test_private_traces_are_capped_at_latest_two_hundred(self):
        alice = self.engine.player_by_name("Alice")
        alice["decision_traces"] = [{"sequence": value} for value in range(200)]
        decision, counter = self.engine.choose_npc_action("Alice")

        result = self.engine.try_npc_action("Alice", decision, counter)

        self.assertTrue(result["ok"])
        traces = self.engine.player_by_name("Alice")["decision_traces"]
        self.assertEqual(len(traces), 200)
        self.assertEqual(traces[0]["sequence"], 1)

    def test_migration_defaults_strategy_counter_without_advancing_deal_counter(self):
        state = copy.deepcopy(self.engine.state)
        original_deal_counter = state["rng_counter"]
        del state["strategy_rng_counter"]

        migrated = self.engine.migrate_state(state)

        self.assertEqual(migrated["strategy_rng_counter"], 0)
        self.assertEqual(migrated["rng_counter"], original_deal_counter)

    def test_missing_game_id_migrates_to_same_replay_identity_on_every_load(self):
        legacy = copy.deepcopy(self.engine.state)
        del legacy["game_id"]
        del legacy["strategy_rng_counter"]
        self.state_path.write_text(json.dumps(legacy), encoding="utf-8")

        first = PokerEngine(self.state_path)
        first.load_state()
        second = PokerEngine(self.state_path)
        second.load_state()
        first_decision = first.choose_npc_action("Alice")
        second_decision = second.choose_npc_action("Alice")

        self.assertEqual(first.state["game_id"], second.state["game_id"])
        self.assertEqual(first_decision, second_decision)

    def test_migration_caps_old_traces_and_rejects_bad_trace_shapes(self):
        legacy = copy.deepcopy(self.engine.state)
        legacy_alice = next(
            player for player in legacy["players"] if player["name"] == "Alice"
        )
        legacy_alice["decision_traces"] = [
            {"sequence": value} for value in range(205)
        ]

        migrated = self.engine.migrate_state(legacy)

        migrated_traces = next(
            player for player in migrated["players"] if player["name"] == "Alice"
        )["decision_traces"]
        self.assertEqual(len(migrated_traces), 200)
        self.assertEqual(migrated_traces[0]["sequence"], 5)

        malformed = copy.deepcopy(self.engine.state)
        next(
            player for player in malformed["players"] if player["name"] == "Alice"
        )["decision_traces"] = {"not": "a list"}
        with self.assertRaisesRegex(InvalidStateError, "decision_traces must be a list"):
            self.engine.migrate_state(malformed)

    def test_invariants_reject_more_than_two_hundred_private_traces(self):
        self.engine.player_by_name("Alice")["decision_traces"] = [
            {"sequence": value} for value in range(201)
        ]

        with self.assertRaisesRegex(InvalidStateError, "at most 200"):
            self.engine.validate_invariants()


if __name__ == "__main__":
    unittest.main()
