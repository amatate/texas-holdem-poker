import unittest

from poker_engine import PokerEngine


def configure_action_state(engine, *, current, highest, last_full_raise, players, acted=()):
    engine.state["current_player"] = next(
        index for index, player in enumerate(engine.state["players"])
        if player["name"] == current
    )
    engine.state["current_round_highest_bet"] = highest
    engine.state["last_raise_increment"] = last_full_raise
    engine.state["raise_closed_for"] = []
    for player in engine.state["players"]:
        chips, street_bet = players[player["name"]]
        player.update(
            chips=chips, current_bet=street_bet, total_bet_in_hand=street_bet,
            has_acted=player["name"] in acted, folded=False, all_in=False,
        )
    engine.state["initial_total_chips"] = engine.pot_total() + sum(
        player["chips"] for player in engine.state["players"]
    )


class TestLegalActions(unittest.TestCase):
    def setUp(self):
        self.engine = PokerEngine()
        self.engine.init_game(["You", "Alice", "Bob"], rng_seed=7)

    def test_zero_cost_call_is_normalized_to_check(self):
        actor = self.engine.state["players"][self.engine.state["current_player"]]
        amount_to_match = self.engine.state["current_round_highest_bet"] - actor["current_bet"]
        actor["chips"] -= amount_to_match
        actor["current_bet"] += amount_to_match
        actor["total_bet_in_hand"] += amount_to_match

        self.engine.process_action(actor["name"], "call")

        self.assertEqual(self.engine.state["event_log"][-1]["action"], "check")

    def test_short_all_in_does_not_reopen_raise_for_players_who_acted(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=60,
            players={"You": (30, 80), "Alice": (900, 100), "Bob": (900, 100)},
            acted={"Alice", "Bob"},
        )

        self.engine.process_action("You", "all_in")

        self.assertEqual(self.engine.state["current_round_highest_bet"], 110)
        self.assertEqual(self.engine.state["event_log"][-1]["action"], "all_in_raise_short")
        self.assertTrue(self.engine.player_by_name("Alice")["has_acted"])
        self.assertTrue(self.engine.player_by_name("Bob")["has_acted"])
        self.assertFalse(self.engine.legal_actions("Alice")["can_raise"])

    def test_raise_closed_player_cannot_advertise_all_in_raise(self):
        configure_action_state(
            self.engine,
            current="Alice", highest=110, last_full_raise=60,
            players={"You": (0, 110), "Alice": (900, 100), "Bob": (900, 100)},
            acted={"You", "Alice", "Bob"},
        )
        self.engine.player_by_name("You")["all_in"] = True
        self.engine.state["raise_closed_for"] = ["Alice", "Bob"]

        actions = self.engine.legal_actions("Alice")["actions"]

        self.assertIn("call", actions)
        self.assertNotIn("all_in", actions)

    def test_below_call_short_all_in_never_lowers_highest_bet(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=50,
            players={"You": (25, 50), "Alice": (900, 100), "Bob": (900, 100)},
        )

        self.engine.process_action("You", "all_in")

        self.assertEqual(self.engine.state["current_round_highest_bet"], 100)
        self.assertEqual(self.engine.state["event_log"][-1]["action"], "all_in_call")

    def test_all_in_call_is_recorded_as_all_in_call(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=50,
            players={"You": (70, 30), "Alice": (900, 100), "Bob": (900, 100)},
        )

        self.engine.process_action("You", "all_in")

        self.assertEqual(self.engine.state["event_log"][-1]["action"], "all_in_call")

    def test_full_raise_all_in_reopens_action(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=50,
            players={"You": (150, 30), "Alice": (900, 100), "Bob": (900, 100)},
            acted={"Alice", "Bob"},
        )

        self.engine.process_action("You", "all_in")

        self.assertEqual(self.engine.state["current_round_highest_bet"], 180)
        self.assertEqual(self.engine.state["last_raise_increment"], 80)
        self.assertEqual(self.engine.state["event_log"][-1]["action"], "all_in_raise")
        self.assertFalse(self.engine.player_by_name("Alice")["has_acted"])
        self.assertTrue(self.engine.legal_actions("Alice")["can_raise"])

    def test_raise_above_stack_is_rejected_before_chips_change(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=50,
            players={"You": (30, 100), "Alice": (900, 100), "Bob": (900, 100)},
        )
        before_chips = self.engine.player_by_name("You")["chips"]

        with self.assertRaises(ValueError):
            self.engine.process_action("You", "raise", 200)

        self.assertEqual(self.engine.player_by_name("You")["chips"], before_chips)
        self.assertEqual(self.engine.state["current_round_highest_bet"], 100)
        self.assertEqual(self.engine.state["event_log"], [])


if __name__ == "__main__":
    unittest.main()
