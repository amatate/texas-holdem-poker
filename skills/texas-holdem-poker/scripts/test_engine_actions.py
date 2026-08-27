import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
            last_action_bet=highest if player["name"] in acted else None,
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

    def test_cumulative_short_all_ins_reopen_raise_at_full_increment(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=60,
            players={"You": (30, 100), "Alice": (60, 100), "Bob": (900, 100)},
            acted={"Bob"},
        )

        self.engine.process_action("You", "all_in")
        self.assertFalse(self.engine.legal_actions("Bob")["can_raise"])
        self.engine.process_action("Alice", "all_in")

        self.assertEqual(self.engine.state["current_round_highest_bet"], 160)
        self.assertEqual(self.engine.get_current_player_name(), "Bob")
        self.assertTrue(self.engine.legal_actions("Bob")["can_raise"])
        self.assertIn("all_in", self.engine.legal_actions("Bob")["actions"])

    def test_cumulative_short_all_ins_below_full_increment_stay_closed(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=60,
            players={"You": (30, 100), "Alice": (50, 100), "Bob": (900, 100)},
            acted={"Bob"},
        )

        self.engine.process_action("You", "all_in")
        self.engine.process_action("Alice", "all_in")

        self.assertEqual(self.engine.state["current_round_highest_bet"], 150)
        self.assertEqual(self.engine.get_current_player_name(), "Bob")
        self.assertFalse(self.engine.legal_actions("Bob")["can_raise"])
        self.assertNotIn("all_in", self.engine.legal_actions("Bob")["actions"])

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

    def test_sole_matched_actor_auto_runs_out_before_ownerless_fold(self):
        self.engine.state.update(
            round="preflop",
            pot=0,
            dealer_button=0,
            current_player=0,
            current_round_highest_bet=10,
            last_raise_increment=10,
        )
        starting_state = {
            "You": (1920, 0),
            "Alice": (70, 10),
            "Bob": (990, 10),
        }
        for player in self.engine.state["players"]:
            chips, current_bet = starting_state[player["name"]]
            player.update(
                chips=chips,
                current_bet=current_bet,
                total_bet_in_hand=current_bet,
                folded=False,
                all_in=False,
                eliminated=False,
                has_acted=False,
            )

        self.engine.process_action("You", "raise", 100)
        self.engine.process_action("Alice", "all_in")
        self.engine.process_action("Bob", "call")
        self.assertEqual(self.engine.state["round"], "flop")
        self.assertEqual(self.engine.get_current_player_name(), "Bob")

        self.engine.process_action("Bob", "fold")

        self.assertEqual(self.engine.state["round"], "finished")
        self.assertEqual(self.engine.state["finish_reason"], "showdown")
        self.assertIsNone(self.engine.get_current_player_name())
        for side_pot in self.engine.state["side_pots"]:
            self.assertTrue(side_pot["eligible"])
            self.assertTrue(
                set(side_pot["winners"]).issubset(side_pot["contributors"])
            )

    def test_injected_ownerless_side_tier_is_rejected(self):
        self.engine.state.update(
            round="flop",
            pot=280,
            current_player=0,
            current_round_highest_bet=0,
            last_raise_increment=10,
        )
        for player in self.engine.state["players"]:
            contribution = {"You": 100, "Alice": 80, "Bob": 100}[
                player["name"]
            ]
            player.update(
                chips=1000 - contribution,
                current_bet=0,
                total_bet_in_hand=contribution,
                folded=player["name"] == "Bob",
                all_in=player["name"] == "Alice",
                eliminated=False,
                has_acted=False,
            )

        with self.assertRaisesRegex(ValueError, "no eligible player"):
            self.engine.process_action("You", "fold")


class TestOrderAndStreetProgression(unittest.TestCase):
    def test_default_button_retains_the_seeded_starting_position(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=16)

        # Seed 16 drew seat 1 before the legacy next-hand button advance.
        self.assertEqual(engine.state["dealer_button"], 2)

    def test_heads_up_button_posts_small_blind_and_acts_first_preflop(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=11, dealer_button=0)

        self.assertEqual(engine.state["small_blind_index"], 0)
        self.assertEqual(engine.state["big_blind_index"], 1)
        self.assertEqual(engine.state["current_player"], 0)

        engine.process_action("You", "call")
        engine.process_action("Alice", "check")

        self.assertEqual(engine.state["round"], "flop")
        self.assertEqual(engine.state["current_player"], 1)

    def test_big_blind_must_act_before_flop_when_action_is_unraised(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=12, dealer_button=0)

        engine.process_action("You", "call")
        engine.process_action("Alice", "call")

        self.assertEqual(engine.state["round"], "preflop")
        self.assertEqual(engine.get_current_player_name(), "Bob")

    def test_street_event_follows_the_action_that_reveals_it(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=15, dealer_button=0)

        engine.process_action("You", "call")
        engine.process_action("Alice", "check")

        self.assertEqual(
            [(event["type"], event.get("player")) for event in engine.state["event_log"]],
            [("action", "You"), ("action", "Alice"), ("street", None)],
        )

    def test_position_traversal_skips_eliminated_seats(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob", "Carol"], rng_seed=13, dealer_button=0)
        engine.state["players"][1]["eliminated"] = True

        small_blind, big_blind, preflop_first, postflop_first = engine.position_indices()

        self.assertEqual((small_blind, big_blind, preflop_first, postflop_first), (2, 3, 0, 2))

    def test_no_eligible_actors_auto_run_out_without_action_event(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], start_chips=5, rng_seed=14, dealer_button=0)

        self.assertEqual(engine.state["round"], "finished")
        self.assertEqual(engine.state["current_player"], -1)
        self.assertEqual(
            [event for event in engine.state["event_log"] if event["type"] == "action"],
            [],
        )
        street_events = [event for event in engine.state["event_log"] if event["type"] == "street"]
        self.assertEqual(
            [(event["street"], len(event["community_cards"])) for event in street_events],
            [("flop", 3), ("turn", 1), ("river", 1)],
        )
        self.assertEqual(
            [card for event in street_events for card in event["community_cards"]],
            engine.state["community_cards"],
        )

    def test_one_caller_against_all_ins_runs_out_after_call(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=17, dealer_button=0)
        configure_action_state(
            engine,
            current="You",
            highest=20,
            last_full_raise=10,
            players={"You": (100, 0), "Alice": (0, 20), "Bob": (0, 20)},
        )
        engine.player_by_name("Alice")["all_in"] = True
        engine.player_by_name("Bob")["all_in"] = True

        engine.process_action("You", "call")

        self.assertEqual(engine.state["round"], "finished")
        self.assertEqual(engine.state["current_player"], -1)
        self.assertEqual(len(engine.state["community_cards"]), 5)
        self.assertEqual(
            [(event["type"], event.get("action")) for event in engine.state["event_log"]],
            [
                ("action", "call"),
                ("street", None),
                ("street", None),
                ("street", None),
                ("showdown_player", None),
                ("showdown_player", None),
                ("showdown_player", None),
                ("pot_award", None),
                ("hand_finished", None),
            ],
        )
        self.assertEqual(
            [
                event["next_player"] for event in engine.state["event_log"]
                if event["type"] in ("action", "street")
            ],
            [None, None, None, None],
        )
        engine.validate_invariants()


class TestCliHardening(unittest.TestCase):
    @staticmethod
    def run_cli(state_path, *arguments):
        environment = dict(os.environ)
        environment["POKER_STATE_FILE"] = str(state_path)
        return subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("poker_engine.py")),
                *arguments,
            ],
            capture_output=True,
            check=False,
            env=environment,
            text=True,
        )

    def test_init_overwrites_existing_empty_tempfile_with_private_safe_view(self):
        with tempfile.NamedTemporaryFile() as state_file:
            state_path = Path(state_file.name)

            result = self.run_cli(
                state_path,
                "init",
                "--players", "You,Alice,Bob",
                "--seed", "41",
            )
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))

        payload = json.loads(result.stdout)
        rendered = json.dumps(payload)
        self.assertEqual(payload["public"]["schema_version"], 2)
        self.assertEqual(payload["public"]["pot_total"], 15)
        self.assertEqual(raw_state["rng_seed"], 41)
        self.assertNotIn("deck", rendered)
        alice = next(
            player for player in payload["public"]["players"]
            if player["name"] == "Alice"
        )
        self.assertNotIn("hole_cards", alice)

    def test_corrupt_state_for_non_init_returns_error_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text("{corrupt", encoding="utf-8")
            before_file = state_path.read_bytes()

            result = self.run_cli(state_path, "show")

            self.assertEqual(state_path.read_bytes(), before_file)

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error"]["code"], "INVALID_STATE")
        self.assertFalse(payload["retryable"])
        self.assertIsNone(payload["legal_actions"])

    def test_unknown_command_is_nonretryable(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=state_path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=45)

            result = self.run_cli(state_path, "not-a-command")

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "COMMAND_ERROR")
        self.assertFalse(payload["retryable"])
        self.assertIsNone(payload["legal_actions"])

    def test_corrupt_action_state_is_nonretryable(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=state_path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=46)
            actor = engine.get_current_player_name()
            engine.state["deck"][0] = "not-a-card"
            engine.save_state()

            result = self.run_cli(
                state_path,
                "action",
                "--player", actor,
                "--type", "call",
            )

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "INVALID_STATE")
        self.assertFalse(payload["retryable"])
        self.assertIsNone(payload["legal_actions"])

    def test_newer_schema_is_a_nonretryable_state_error(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text(
                json.dumps({"schema_version": 999}), encoding="utf-8"
            )

            result = self.run_cli(state_path, "show")

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "INVALID_STATE")
        self.assertFalse(payload["retryable"])
        self.assertIsNone(payload["legal_actions"])

    def test_nonobject_saved_state_is_a_nonretryable_state_error(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text("[]", encoding="utf-8")

            result = self.run_cli(state_path, "show")

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "INVALID_STATE")
        self.assertFalse(payload["retryable"])
        self.assertIsNone(payload["legal_actions"])

    def test_invalid_action_cli_returns_structured_private_safe_error(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=state_path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=44)
            actor = engine.get_current_player_name()
            opponent_cards = list(next(
                player["hole_cards"] for player in engine.state["players"]
                if player["name"] != actor
            ))
            before_file = state_path.read_bytes()

            result = self.run_cli(
                state_path,
                "action",
                "--player", actor,
                "--type", "raise",
                "--amount", "1",
            )

            self.assertEqual(state_path.read_bytes(), before_file)

        self.assertNotEqual(result.returncode, 0)
        payload = json.loads(result.stdout)
        rendered = json.dumps(payload)
        self.assertEqual(
            set(payload), {"ok", "error", "legal_actions", "retryable"}
        )
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error"]["code"], "INVALID_ACTION")
        self.assertTrue(payload["retryable"])
        self.assertIn("raise", payload["legal_actions"]["actions"])
        self.assertNotIn("deck", rendered)
        for card in opponent_cards:
            self.assertNotIn(card, rendered)


if __name__ == "__main__":
    unittest.main()
