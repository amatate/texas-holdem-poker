import copy
import json
import io
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from poker_engine import PersistenceError, PokerEngine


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
    overridden_cards = set(community_cards)
    for cards in hole_cards.values():
        overridden_cards.update(cards)
    engine.state["deck"] = [
        card for card in engine.state["deck"]
        if card not in overridden_cards
    ]
    engine.state["initial_total_chips"] = len(names) * 1000


def configure_finished_tournament(engine):
    engine.init_game(["You", "Alice", "Bob"], rng_seed=40, dealer_button=0)
    end_stacks = {"You": 3000, "Alice": 0, "Bob": 0}
    for player in engine.state["players"]:
        player.update(
            chips=end_stacks[player["name"]],
            current_bet=0,
            total_bet_in_hand=1000,
            folded=False,
            all_in=player["name"] != "You",
        )
    engine.state.update(
        round="finished",
        current_player=-1,
        finish_reason="showdown",
        tournament_finished=False,
        showdown_results=[
            {
                "name": "You",
                "hole_cards": list(engine.player_by_name("You")["hole_cards"]),
                "hand_rank_name": "Straight Flush",
                "won_chips": 3000,
                "score_repr": "(8, [14])",
            }
        ],
        gross_payouts={"You": 3000, "Alice": 0, "Bob": 0},
        invested={"You": 1000, "Alice": 1000, "Bob": 1000},
        uncalled_returns={},
        net_results={"You": 2000, "Alice": -1000, "Bob": -1000},
        side_pots=[],
        winners=["You"],
    )
    return end_stacks


def configure_terminal_showdown(engine):
    configure_showdown_state(
        engine,
        contributions={"You": 1000, "Alice": 1000, "Bob": 1000},
        hole_cards={
            "You": ["As", "Ks"],
            "Alice": ["Qc", "Qh"],
            "Bob": ["2c", "2d"],
        },
        community_cards=["Qs", "Js", "10s", "3c", "4d"],
    )
    engine.execute_showdown()


def run_legal_random_walk(engine, seed, accepted_action_target):
    action_rng = random.Random(seed)
    player_names = [player["name"] for player in engine.state["players"]]
    initial_game_seed = engine.state.get("rng_seed") or 0
    accepted_actions = 0
    restart_count = 0

    while accepted_actions < accepted_action_target:
        if engine.state["round"] == "finished":
            if engine.state.get("tournament_finished"):
                restart_count += 1
                engine.init_game(
                    player_names,
                    rng_seed=initial_game_seed + restart_count,
                )
            else:
                engine.start_next_hand()
            engine.validate_invariants()
            continue

        actor = engine.get_current_player_name()
        legal = engine.legal_actions(actor)
        action = action_rng.choice(legal["actions"])
        amount = 0
        if action == "raise":
            amount = action_rng.randint(
                legal["min_raise_to"], legal["max_raise_to"]
            )
        engine.process_action(actor, action, amount)
        accepted_actions += 1
        engine.validate_invariants()

    return accepted_actions


def finish_hand_by_folding(engine):
    while engine.state["round"] != "finished":
        engine.process_action(engine.get_current_player_name(), "fold")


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

    def test_seedless_game_persists_an_actual_replay_seed(self):
        engine = PokerEngine()

        engine.init_game(["You", "Alice", "Bob"])

        self.assertIs(type(engine.state["rng_seed"]), int)
        self.assertGreaterEqual(engine.state["rng_seed"], 0)
        self.assertIs(type(engine.state["rng_counter"]), int)
        self.assertGreater(engine.state["rng_counter"], 0)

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

    def test_migration_normalizes_legacy_seedless_rng_metadata(self):
        old = {
            "schema_version": 2,
            "game_id": "legacy-seedless-game",
            "rng_seed": None,
            "players": [
                {"name": "You", "chips": 1000},
                {"name": "Alice", "chips": 1000},
            ],
            "pot": 0,
            "hand_count": 3,
        }

        first = PokerEngine().migrate_state(copy.deepcopy(old))
        second = PokerEngine().migrate_state(copy.deepcopy(old))

        self.assertIs(type(first["rng_seed"]), int)
        self.assertEqual(first["rng_seed"], second["rng_seed"])
        self.assertEqual(first["rng_counter"], 3)


class TestDeterministicRngPersistence(unittest.TestCase):
    @staticmethod
    def deal_signature(engine):
        return {
            "dealer_button": engine.state["dealer_button"],
            "deck": list(engine.state["deck"]),
            "hole_cards": {
                player["name"]: list(player["hole_cards"])
                for player in engine.state["players"]
            },
            "rng_counter": engine.state.get("rng_counter"),
        }

    def test_future_hand_matches_uninterrupted_and_reloaded_play(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            uninterrupted_path = directory / "uninterrupted.json"
            reloaded_path = directory / "reloaded.json"
            uninterrupted = PokerEngine(state_file=uninterrupted_path)
            uninterrupted.init_game(["You", "Alice", "Bob"], rng_seed=2718)
            finish_hand_by_folding(uninterrupted)
            reloaded_path.write_bytes(uninterrupted_path.read_bytes())

            uninterrupted.start_next_hand()
            reloaded = PokerEngine(state_file=reloaded_path)
            reloaded.load_state()
            reloaded.start_next_hand()

        self.assertEqual(
            self.deal_signature(uninterrupted), self.deal_signature(reloaded)
        )

    def test_failed_save_retry_reuses_the_same_candidate_randomness(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            retry_path = directory / "retry.json"
            control_path = directory / "control.json"
            retrying = PokerEngine(state_file=retry_path)
            retrying.init_game(["You", "Alice", "Bob"], rng_seed=3141)
            finish_hand_by_folding(retrying)
            control = copy.deepcopy(retrying)
            control.state_file = control_path
            control.save_state()
            before_state = copy.deepcopy(retrying.state)
            before_file = retry_path.read_bytes()
            real_save = retrying.save_state_atomic

            def reject_save(_state=None):
                raise OSError("injected save failure")

            retrying.save_state_atomic = reject_save
            with self.assertRaisesRegex(OSError, "injected save failure"):
                retrying.start_next_hand()
            self.assertEqual(retrying.state, before_state)
            self.assertEqual(retry_path.read_bytes(), before_file)

            retrying.save_state_atomic = real_save
            retrying.start_next_hand()
            control.start_next_hand()

        self.assertEqual(self.deal_signature(retrying), self.deal_signature(control))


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


class TestIdentityAndCardInvariants(unittest.TestCase):
    def test_init_rejects_empty_player_name_without_changing_state(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=71)
        before = copy.deepcopy(engine.state)

        with self.assertRaisesRegex(ValueError, "non-empty player name"):
            engine.init_game(["You", "   "], rng_seed=72)

        self.assertEqual(engine.state, before)

    def test_init_rejects_duplicate_player_name_without_changing_state(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=73)
        before = copy.deepcopy(engine.state)

        with self.assertRaisesRegex(ValueError, "duplicate player name"):
            engine.init_game(["You", "You"], rng_seed=74)

        self.assertEqual(engine.state, before)

    def test_load_rejects_empty_or_duplicate_migrated_player_names(self):
        invalid_name_sets = (["You", ""], ["You", "You"])
        with tempfile.TemporaryDirectory() as directory:
            for index, names in enumerate(invalid_name_sets):
                with self.subTest(names=names):
                    path = Path(directory) / f"invalid-{index}.json"
                    path.write_text(json.dumps({
                        "players": [
                            {"name": name, "chips": 1000} for name in names
                        ],
                        "pot": 0,
                        "hand_count": 0,
                    }), encoding="utf-8")
                    engine = PokerEngine(state_file=path)

                    with self.assertRaisesRegex(
                        ValueError, "player name|duplicate player name"
                    ):
                        engine.load_state()

    def test_invariant_rejects_duplicate_player_names(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=75)
        engine.state["players"][1]["name"] = "You"

        with self.assertRaisesRegex(ValueError, "duplicate player name"):
            engine.validate_invariants()

    def test_invariant_rejects_noncanonical_card_code(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=76)
        engine.state["deck"][0] = "1s"

        with self.assertRaisesRegex(ValueError, "invalid card code"):
            engine.validate_invariants()

    def test_invariant_rejects_duplicate_card_inside_deck(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=77)
        engine.state["deck"][1] = engine.state["deck"][0]

        with self.assertRaisesRegex(ValueError, "duplicate card in deck"):
            engine.validate_invariants()

    def test_invariant_rejects_deck_and_dealt_overlap(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=78)
        engine.state["deck"][0] = engine.state["players"][0]["hole_cards"][0]

        with self.assertRaisesRegex(ValueError, "deck and dealt cards overlap"):
            engine.validate_invariants()

    def test_invariant_rejects_more_than_two_hole_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=79)
        engine.state["players"][0]["hole_cards"].append(engine.state["deck"].pop())

        with self.assertRaisesRegex(ValueError, "at most 2 hole cards"):
            engine.validate_invariants()

    def test_invariant_rejects_more_than_five_community_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=80)
        for _ in range(6):
            engine.state["community_cards"].append(engine.state["deck"].pop())

        with self.assertRaisesRegex(ValueError, "at most 5 community cards"):
            engine.validate_invariants()

    def test_invariant_rejects_more_than_fifty_two_tracked_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=81)
        engine.state["deck"] = [
            f"{rank}{suit}"
            for rank in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
            for suit in "shdc"
        ] + ["As"]
        for player in engine.state["players"]:
            player["hole_cards"] = []

        with self.assertRaisesRegex(ValueError, "more than 52 cards"):
            engine.validate_invariants()

    def test_load_rejects_corrupt_card_overlap_during_migration(self):
        old = {
            "players": [
                {"name": "You", "chips": 1000, "hole_cards": ["As"]},
                {"name": "Alice", "chips": 1000},
            ],
            "deck": ["As", "Kh"],
            "community_cards": [],
            "pot": 0,
            "hand_count": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt-cards.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            engine = PokerEngine(state_file=path)

            with self.assertRaisesRegex(ValueError, "deck and dealt cards overlap"):
                engine.load_state()


class TestPersistenceAndHistoryContinued(unittest.TestCase):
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

    def test_hand_summary_archives_filtered_deep_copied_events_and_actions(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=61)
        finish_hand_by_folding(engine)
        historical = copy.deepcopy(engine.state["event_log"][0])
        historical.update(event_id=1, hand_count=0)
        for event in engine.state["event_log"]:
            event["event_id"] += 1
        engine.state["event_log"].insert(0, historical)
        expected_events = copy.deepcopy([
            event for event in engine.state["event_log"]
            if event["hand_count"] == engine.state["hand_count"]
        ])

        engine.start_next_hand()

        summary = engine.state["hand_summaries"][-1]
        self.assertEqual(summary.get("events"), expected_events)
        self.assertEqual(
            summary.get("actions"),
            [event for event in expected_events if event["type"] == "action"],
        )
        self.assertTrue(all(
            event["hand_count"] == summary["hand_count"]
            for event in summary["events"]
        ))
        engine.state["event_log"][1]["action"] = "tampered"
        self.assertEqual(summary["events"], expected_events)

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

    def test_partial_showdown_snapshot_is_rejected(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=9)

        with self.assertRaisesRegex(ValueError, "missing required fields"):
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

    def test_append_event_rejects_missing_required_action_fields(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=12)

        with self.assertRaisesRegex(ValueError, "missing required fields"):
            engine.append_event(
                player=engine.get_current_player_name(),
                action="fold",
            )

        self.assertEqual(engine.state["event_log"], [])

    def test_invariant_rejects_action_event_missing_normalized_field(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=13)
        engine.process_action(engine.get_current_player_name(), "call")
        del engine.state["event_log"][0]["amount_added"]

        with self.assertRaisesRegex(ValueError, "missing required fields"):
            engine.validate_invariants()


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
        showdown_events = [
            event for event in engine.state["event_log"]
            if event["type"] == "showdown_player"
        ]
        self.assertEqual(
            {event["player"] for event in showdown_events},
            {"You", "Alice", "Bob"},
        )
        self.assertTrue(all(len(event["hole_cards"]) == 2 for event in showdown_events))
        self.assertTrue(all(
            event["gross_payout"] - event["invested"] == event["net_result"]
            for event in showdown_events
        ))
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


class TestEngineHardening(unittest.TestCase):
    def test_short_blind_next_hand_can_auto_finish_across_hand_boundary(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=39, dealer_button=0)
        engine.state.update(
            round="finished",
            current_player=-1,
            current_round_highest_bet=10,
            initial_total_chips=6000,
        )
        engine.player_by_name("You").update(
            chips=5995, current_bet=0, total_bet_in_hand=0,
            folded=False, all_in=False, eliminated=False,
        )
        engine.player_by_name("Alice").update(
            chips=5, current_bet=0, total_bet_in_hand=0,
            folded=False, all_in=False, eliminated=False,
        )

        engine.start_next_hand()

        self.assertEqual(engine.state["hand_count"], 2)
        self.assertEqual(engine.state["round"], "finished")
        engine.validate_invariants()

    def test_auto_runout_that_ends_tournament_is_finalized_before_return(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=2, dealer_button=0)
        engine.state.update(
            round="finished",
            current_player=-1,
            current_round_highest_bet=10,
            initial_total_chips=6000,
        )
        engine.player_by_name("You").update(
            chips=5995, current_bet=0, total_bet_in_hand=0,
            folded=False, all_in=False, eliminated=False,
        )
        engine.player_by_name("Alice").update(
            chips=5, current_bet=0, total_bet_in_hand=0,
            folded=False, all_in=False, eliminated=False,
        )

        engine.start_next_hand()

        self.assertEqual(engine.state["round"], "finished")
        self.assertTrue(engine.state["tournament_finished"])
        self.assertEqual(engine.state["tournament_winner"], "You")
        self.assertEqual(
            [event["type"] for event in engine.state["event_log"][-2:]],
            ["elimination", "tournament_finished"],
        )
        self.assertEqual(engine.state["hand_summaries"][-1]["hand_count"], 2)
        self.assertEqual(
            engine.state["hand_summaries"][-1]["events"][-2:],
            engine.state["event_log"][-2:],
        )
        engine.validate_invariants()

    def test_invalid_action_is_atomic_and_returns_retryable_legal_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=41)
            actor = engine.get_current_player_name()
            before_state = copy.deepcopy(engine.state)
            before_file = path.read_bytes()

            result = engine.try_action(actor, "raise", 1)

            self.assertEqual(engine.state, before_state)
            self.assertEqual(path.read_bytes(), before_file)

        self.assertEqual(
            set(result), {"ok", "error", "legal_actions", "retryable"}
        )
        self.assertIs(result["ok"], False)
        self.assertEqual(result["error"]["code"], "INVALID_ACTION")
        self.assertTrue(result["retryable"])
        self.assertEqual(
            result["legal_actions"],
            {
                "actions": ["fold", "call", "raise", "all_in"],
                "to_call": 10,
                "min_raise_to": 20,
                "max_raise_to": 1000,
                "can_raise": True,
            },
        )

    def test_wrong_player_error_returns_current_actor_legal_actions(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=42)
        actor = engine.get_current_player_name()
        wrong_player = next(
            player["name"] for player in engine.state["players"]
            if player["name"] != actor
        )

        result = engine.try_action(wrong_player, "fold")

        self.assertIs(result["ok"], False)
        self.assertEqual(result["error"]["code"], "INVALID_ACTION")
        self.assertTrue(result["retryable"])
        self.assertEqual(result["legal_actions"], engine.legal_actions(actor))
        self.assertEqual(engine.get_current_player_name(), actor)

    def test_corrupt_state_error_is_nonretryable_without_legal_action_lookup(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=45)
        actor = engine.get_current_player_name()
        engine.state["deck"][0] = "bad-card"
        real_legal_actions = engine.legal_actions
        legal_action_calls = 0

        def count_legal_actions(player_name):
            nonlocal legal_action_calls
            legal_action_calls += 1
            return real_legal_actions(player_name)

        engine.legal_actions = count_legal_actions
        result = engine.try_action(actor, "call")

        self.assertEqual(result["error"]["code"], "INVALID_STATE")
        self.assertFalse(result["retryable"])
        self.assertIsNone(result["legal_actions"])
        self.assertEqual(legal_action_calls, 0)

    def test_structurally_corrupt_state_is_nonretryable_state_error(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=49)
        engine.state["players"] = "not-a-player-list"
        legal_action_calls = 0

        def count_legal_actions(_player_name):
            nonlocal legal_action_calls
            legal_action_calls += 1
            return {}

        engine.legal_actions = count_legal_actions
        result = engine.try_action("You", "call")

        self.assertEqual(result["error"]["code"], "INVALID_STATE")
        self.assertFalse(result["retryable"])
        self.assertIsNone(result["legal_actions"])
        self.assertEqual(legal_action_calls, 0)

    def test_persistence_error_is_nonretryable_without_error_path_legal_lookup(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=46)
        actor = engine.get_current_player_name()
        real_legal_actions = engine.legal_actions
        legal_action_calls = 0

        def count_legal_actions(player_name):
            nonlocal legal_action_calls
            legal_action_calls += 1
            return real_legal_actions(player_name)

        def reject_save(_state=None):
            raise OSError("disk unavailable")

        engine.legal_actions = count_legal_actions
        engine.save_state_atomic = reject_save
        try:
            result = engine.try_action(actor, "call")
        except Exception as error:
            self.fail(f"try_action leaked persistence error: {error!r}")

        self.assertEqual(result["error"]["code"], "PERSISTENCE_ERROR")
        self.assertFalse(result["retryable"])
        self.assertIsNone(result["legal_actions"])
        self.assertEqual(legal_action_calls, 1)

    def test_typed_persistence_error_stays_a_persistence_error(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=50)
        actor = engine.get_current_player_name()

        def reject_save(_state=None):
            raise PersistenceError("typed persistence failure")

        engine.save_state_atomic = reject_save
        result = engine.try_action(actor, "call")

        self.assertEqual(result["error"]["code"], "PERSISTENCE_ERROR")
        self.assertFalse(result["retryable"])
        self.assertIsNone(result["legal_actions"])

    def test_internal_error_is_nonretryable_without_legal_action_lookup(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=47)
        actor = engine.get_current_player_name()
        legal_action_calls = 0

        def count_legal_actions(_player_name):
            nonlocal legal_action_calls
            legal_action_calls += 1
            return {}

        def fail_internally(*_args, **_kwargs):
            raise RuntimeError("injected internal failure")

        engine.legal_actions = count_legal_actions
        engine.process_action = fail_internally
        try:
            result = engine.try_action(actor, "call")
        except Exception as error:
            self.fail(f"try_action leaked internal error: {error!r}")

        self.assertEqual(result["error"]["code"], "INTERNAL_ERROR")
        self.assertFalse(result["retryable"])
        self.assertIsNone(result["legal_actions"])
        self.assertEqual(legal_action_calls, 0)

    def test_success_returns_player_view_without_raw_state(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=43)
        actor = engine.get_current_player_name()
        actor_cards = list(engine.player_by_name(actor)["hole_cards"])

        result = engine.try_action(actor, "call")

        self.assertEqual(set(result), {"ok", "state"})
        self.assertIs(result["ok"], True)
        self.assertNotIn("deck", result["state"])
        self.assertNotIn("hand_summaries", result["state"])
        viewed_actor = next(
            player for player in result["state"]["players"]
            if player["name"] == actor
        )
        self.assertEqual(viewed_actor["hole_cards"], actor_cards)
        for player in result["state"]["players"]:
            if player["name"] != actor:
                self.assertNotIn("hole_cards", player)

    def test_tournament_end_archives_and_retains_final_hand_without_dealing(self):
        engine = PokerEngine()
        end_stacks = configure_finished_tournament(engine)
        hand_count = engine.state["hand_count"]
        deck = list(engine.state["deck"])
        hole_cards = {
            player["name"]: list(player["hole_cards"])
            for player in engine.state["players"]
        }
        retained_fields = (
            "showdown_results", "gross_payouts", "invested",
            "uncalled_returns", "net_results", "side_pots", "winners",
            "finish_reason",
        )
        final_hand = {
            field: copy.deepcopy(engine.state[field]) for field in retained_fields
        }

        engine.start_next_hand()

        self.assertTrue(engine.state["tournament_finished"])
        self.assertEqual(engine.state["hand_count"], hand_count)
        self.assertEqual(engine.state["deck"], deck)
        self.assertEqual(
            {
                player["name"]: player["hole_cards"]
                for player in engine.state["players"]
            },
            hole_cards,
        )
        self.assertEqual(
            {field: engine.state[field] for field in retained_fields},
            final_hand,
        )
        eliminated = {
            player["name"]: player["eliminated"]
            for player in engine.state["players"]
        }
        self.assertEqual(
            eliminated, {"You": False, "Alice": True, "Bob": True}
        )
        summary = engine.state["hand_summaries"][-1]
        self.assertEqual(summary["showdown_results"], final_hand["showdown_results"])
        self.assertEqual(summary["final_stacks"], end_stacks)

    def test_terminal_lifecycle_events_are_archived_once(self):
        engine = PokerEngine()
        configure_terminal_showdown(engine)

        engine.start_next_hand()

        lifecycle = [
            event for event in engine.state["event_log"]
            if event["type"] in ("elimination", "tournament_finished")
        ]
        self.assertEqual(
            [(event["type"], event.get("player"), event.get("winner"))
             for event in lifecycle],
            [
                ("elimination", "Alice", None),
                ("elimination", "Bob", None),
                ("tournament_finished", None, "You"),
            ],
        )
        self.assertEqual(
            engine.state["hand_summaries"][-1]["events"][-3:], lifecycle
        )
        first_lifecycle = copy.deepcopy(lifecycle)
        first_summary = copy.deepcopy(engine.state["hand_summaries"])

        engine.start_next_hand()

        self.assertEqual(
            [event for event in engine.state["event_log"]
             if event["type"] in ("elimination", "tournament_finished")],
            first_lifecycle,
        )
        self.assertEqual(engine.state["hand_summaries"], first_summary)

    def test_elimination_event_is_not_repeated_in_later_hands(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=48)
        engine.state.update(
            round="finished",
            current_player=-1,
            finish_reason="all_others_folded",
            pot=0,
            current_round_highest_bet=0,
        )
        for player in engine.state["players"]:
            player.update(
                chips={"You": 1500, "Alice": 0, "Bob": 1500}[player["name"]],
                current_bet=0,
                total_bet_in_hand=0,
                folded=False,
                all_in=False,
                eliminated=False,
            )

        engine.start_next_hand()
        finish_hand_by_folding(engine)
        engine.start_next_hand()

        alice_eliminations = [
            event for event in engine.state["event_log"]
            if event["type"] == "elimination" and event["player"] == "Alice"
        ]
        self.assertEqual(len(alice_eliminations), 1)

    def test_terminal_showdown_snapshot_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            configure_terminal_showdown(engine)
            engine.start_next_hand()
            before_state = copy.deepcopy(engine.state)
            before_file = path.read_bytes()
            self.assertIsNotNone(engine.state.get("showdown_snapshot"))

            with self.assertRaisesRegex(ValueError, "showdown snapshot is immutable"):
                engine.apply_and_save(
                    lambda state: state["showdown_snapshot"][0].update(
                        hole_cards=["2s", "3s"]
                    )
                )

            self.assertEqual(engine.state, before_state)
            self.assertEqual(path.read_bytes(), before_file)

    def test_seeded_random_walk_accepts_five_thousand_legal_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = PokerEngine(state_file=Path(directory) / "state.json")
            engine.init_game(
                ["You", "A", "B", "C", "D", "E"], rng_seed=43
            )

            accepted_actions = run_legal_random_walk(
                engine, seed=99, accepted_action_target=5000
            )

        self.assertEqual(accepted_actions, 5000)
        engine.validate_invariants()
