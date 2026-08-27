import json
import unittest
from dataclasses import FrozenInstanceError

from npc_strategy import LegalActions, NPCObservation, build_context
from poker_engine import PokerEngine
from state_views import _position_for_player, npc_observation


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


if __name__ == "__main__":
    unittest.main()
