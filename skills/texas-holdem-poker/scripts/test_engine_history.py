import copy
import json
import io
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from poker_engine import PokerEngine


def configure_showdown_state(
    engine, contributions, hole_cards, community_cards, dealer_button=0
):
    names = list(contributions)
    engine.init_game(names, rng_seed=20, dealer_button=dealer_button)
    engine.state.update(
        round="showdown",
        community_cards=list(community_cards),
        pot=sum(contributions.values()),
        current_player=-1,
    )
    for player in engine.state["players"]:
        invested = contributions[player["name"]]
        player.update(
            hole_cards=list(hole_cards[player["name"]]),
            chips=1000 - invested,
            current_bet=0,
            total_bet_in_hand=invested,
            folded=False,
            all_in=invested == 1000,
        )
    engine.state["initial_total_chips"] = len(names) * 1000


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

    def test_saved_transition_rejects_rewritten_event_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=7)
            engine.process_action(engine.get_current_player_name(), "call")
            before_file = path.read_bytes()
            before_state = json.loads(json.dumps(engine.state))

            with self.assertRaisesRegex(ValueError, "event log prefix"):
                engine.apply_and_save(
                    lambda state: state["event_log"][0].update(action="fold")
                )

            self.assertEqual(engine.state, before_state)
            self.assertEqual(path.read_bytes(), before_file)

    def test_saved_transition_rejects_removed_event_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=8)
            engine.process_action(engine.get_current_player_name(), "call")
            before_file = path.read_bytes()
            before_state = json.loads(json.dumps(engine.state))

            with self.assertRaisesRegex(ValueError, "event log prefix"):
                engine.apply_and_save(lambda state: state["event_log"].pop())

            self.assertEqual(engine.state, before_state)
            self.assertEqual(path.read_bytes(), before_file)

    def test_generic_showdown_event_rejects_hole_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=9)

        with self.assertRaisesRegex(ValueError, "private or unsupported"):
            engine.append_event(
                "showdown_player", player="Alice", hole_cards=["As", "Ks"]
            )

    def test_invariant_rejects_fractional_chip_values(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=10)

        with self.assertRaisesRegex(ValueError, "integer"):
            engine.apply_and_save(lambda state: state.update(pot=0.0))

    def test_public_event_snapshots_mutable_values(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=11)
        community_cards = ["As", "Ks", "Qs"]
        event = engine.append_event(
            "street",
            street="flop",
            community_cards=community_cards,
            pot_total=0,
            next_player="Alice",
        )

        community_cards.append("Js")

        self.assertEqual(event["community_cards"], ["As", "Ks", "Qs"])


class TestPotAccounting(unittest.TestCase):
    def test_pot_total_includes_unsettled_street_bets(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=21, dealer_button=0)

        self.assertEqual(engine.pot_total(), 15)

    def test_uncalled_excess_is_returned_before_side_pots(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 500, "Alice": 300, "Bob": 100},
            hole_cards={
                "You": ["As", "Ks"],
                "Alice": ["Qc", "Qh"],
                "Bob": ["2c", "2d"],
            },
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )

        result = engine.execute_showdown()

        self.assertEqual(result["uncalled_returns"], {"You": 200})
        self.assertEqual(
            result["gross_payouts"], {"You": 900, "Alice": 0, "Bob": 0}
        )
        self.assertEqual(sum(result["gross_payouts"].values()), 900)
        self.assertEqual(
            result["net_results"], {"You": 400, "Alice": -300, "Bob": -100}
        )
        self.assertEqual(engine.state["gross_payouts"], result["gross_payouts"])

    def test_split_pot_odd_chip_follows_button_order(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 5, "Alice": 5, "Bob": 5},
            hole_cards={
                "You": ["Ah", "2c"],
                "Alice": ["Ad", "3c"],
                "Bob": ["Kc", "Qd"],
            },
            community_cards=["9s", "9h", "5d", "6d", "7c"],
            dealer_button=2,
        )

        result = engine.execute_showdown()

        self.assertEqual(result["gross_payouts"]["You"], 8)
        self.assertEqual(result["gross_payouts"]["Alice"], 7)
        self.assertEqual(result["side_pots"][0]["payouts"], {"You": 8, "Alice": 7})

    def test_folded_contribution_stays_in_pot_but_folded_player_is_ineligible(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 100, "Alice": 100, "Bob": 100},
            hole_cards={
                "You": ["As", "Ks"],
                "Alice": ["Qc", "Qh"],
                "Bob": ["2c", "2d"],
            },
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )
        engine.player_by_name("Bob")["folded"] = True

        result = engine.execute_showdown()

        self.assertEqual(result["side_pots"][0]["contributors"], ["You", "Alice", "Bob"])
        self.assertEqual(result["side_pots"][0]["eligible"], ["You", "Alice"])
        self.assertEqual(result["gross_payouts"], {"You": 300, "Alice": 0, "Bob": 0})
        revealed = [
            event["player"] for event in engine.state["event_log"]
            if event["type"] == "showdown_player"
        ]
        self.assertNotIn("Bob", revealed)

    def test_more_than_one_side_pot_can_have_different_winners(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 50, "Alice": 100, "Bob": 200, "Carol": 200},
            hole_cards={
                "You": ["As", "Ks"],
                "Alice": ["Qc", "Qh"],
                "Bob": ["2c", "2d"],
                "Carol": ["7c", "6h"],
            },
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )

        result = engine.execute_showdown()

        self.assertEqual([pot["amount"] for pot in result["side_pots"]], [200, 150, 200])
        self.assertEqual(
            [pot["winners"] for pot in result["side_pots"]],
            [["You"], ["Alice"], ["Bob"]],
        )
        self.assertEqual(
            result["gross_payouts"],
            {"You": 200, "Alice": 150, "Bob": 200, "Carol": 0},
        )
        self.assertEqual(sum(result["gross_payouts"].values()), 550)

    def test_showdown_events_follow_return_reveal_award_finish_order(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 500, "Alice": 300, "Bob": 100},
            hole_cards={
                "You": ["As", "Ks"],
                "Alice": ["Qc", "Qh"],
                "Bob": ["2c", "2d"],
            },
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )

        engine.execute_showdown()

        self.assertEqual(
            [event["type"] for event in engine.state["event_log"]],
            [
                "uncalled_return",
                "showdown_player", "showdown_player", "showdown_player",
                "pot_award", "pot_award",
                "hand_finished",
            ],
        )
        self.assertFalse(any("hole_cards" in event for event in engine.state["event_log"]))
        self.assertEqual(engine.state["event_log"][-1]["pot_total"], 0)

    def test_all_others_folded_records_payout_without_revealing_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=23, dealer_button=0)

        engine.process_action("You", "fold")

        self.assertEqual(engine.state["finish_reason"], "all_others_folded")
        self.assertEqual(
            [event["type"] for event in engine.state["event_log"]],
            ["action", "uncalled_return", "pot_award", "hand_finished"],
        )
        self.assertNotIn("showdown_results", engine.state)
        self.assertFalse(any("hole_cards" in event for event in engine.state["event_log"]))
        self.assertEqual(engine.state["gross_payouts"], {"You": 0, "Alice": 15})
        with redirect_stdout(io.StringIO()) as output:
            engine.print_state_json()
        public_players = json.loads(output.getvalue())["public"]["players"]
        self.assertNotIn("hole_cards", next(p for p in public_players if p["name"] == "Alice"))

    def test_structured_payouts_preserve_integer_chip_invariant(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 5, "Alice": 5},
            hole_cards={"You": ["As", "Ks"], "Alice": ["Qc", "Qh"]},
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )
        engine.execute_showdown()
        engine.state["gross_payouts"]["You"] = 10.0

        with self.assertRaisesRegex(ValueError, "integer"):
            engine.validate_invariants()

    def test_next_hand_archives_structured_accounting_before_clearing(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 500, "Alice": 300, "Bob": 100},
            hole_cards={
                "You": ["As", "Ks"],
                "Alice": ["Qc", "Qh"],
                "Bob": ["2c", "2d"],
            },
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )
        engine.execute_showdown()
        accounting_fields = (
            "gross_payouts", "invested", "uncalled_returns", "net_results",
            "side_pots", "winners", "finish_reason",
        )
        completed_accounting = {
            field: copy.deepcopy(engine.state[field]) for field in accounting_fields
        }
        completed_side_pots = engine.state["side_pots"]

        engine.start_next_hand()

        summary = engine.state["hand_summaries"][-1]
        self.assertTrue(set(accounting_fields).issubset(summary))
        self.assertEqual(
            {field: summary[field] for field in accounting_fields},
            completed_accounting,
        )
        completed_side_pots[0]["contributors"].append("Mallory")
        self.assertNotIn("Mallory", summary["side_pots"][0]["contributors"])
