import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from poker_engine import PokerEngine
from state_views import debug_view, npc_view, player_view, public_view


class TestStateViews(unittest.TestCase):
    def setUp(self):
        self.engine = PokerEngine()
        self.engine.init_game(["You", "Alice", "Bob"], rng_seed=31)

    def test_preflop_player_sees_only_own_cards(self):
        view = player_view(self.engine.state, "You")
        visible = {player["name"]: player.get("hole_cards") for player in view["players"]}

        self.assertEqual(
            visible,
            {
                "You": self.engine.player_by_name("You")["hole_cards"],
                "Alice": None,
                "Bob": None,
            },
        )
        self.assertNotIn("players_current_hands", view)
        self.assertNotIn("score", json.dumps(view))

    def test_flop_public_and_player_views_keep_opponent_cards_private(self):
        self.engine.state["round"] = "flop"
        self.engine.state["community_cards"] = ["2s", "3h", "4d"]

        public = public_view(self.engine.state)
        player = player_view(self.engine.state, "You")

        self.assertEqual(public["community_cards"], ["2s", "3h", "4d"])
        self.assertTrue(all("hole_cards" not in row for row in public["players"]))
        self.assertNotIn("hole_cards", next(row for row in player["players"] if row["name"] == "Alice"))
        self.assertEqual(
            next(row for row in player["players"] if row["name"] == "You")["hole_cards"],
            self.engine.player_by_name("You")["hole_cards"],
        )

    def test_fold_win_does_not_reveal_any_opponent_cards(self):
        self.engine.state["round"] = "finished"
        self.engine.state["finish_reason"] = "all_others_folded"

        view = player_view(self.engine.state, "You")
        rendered = json.dumps(view)

        self.assertNotIn("showdown_results", view)
        for opponent in ("Alice", "Bob"):
            cards = self.engine.player_by_name(opponent)["hole_cards"]
            self.assertNotIn(json.dumps(cards), rendered)

    def test_showdown_reveals_only_non_folded_guarded_participants(self):
        self.engine.state.update(
            round="finished", finish_reason="showdown", current_player=-1
        )
        self.engine.player_by_name("Bob")["folded"] = True
        snapshot = [
            {
                "name": player["name"],
                "hole_cards": list(player["hole_cards"]),
                "hand_rank_name": "High Card",
                "won_chips": 0,
                "score_repr": "(0, [14])",
            }
            for player in self.engine.state["players"]
            if not player["folded"]
        ]
        self.engine.state["showdown_results"] = copy.deepcopy(snapshot)
        self.engine.state["showdown_snapshot"] = copy.deepcopy(snapshot)

        view = public_view(self.engine.state)
        players = {player["name"]: player for player in view["players"]}

        self.assertIn("hole_cards", players["You"])
        self.assertIn("hole_cards", players["Alice"])
        self.assertNotIn("hole_cards", players["Bob"])
        self.assertEqual(
            [row["name"] for row in view["showdown_results"]], ["You", "Alice"]
        )

    def test_terminal_view_keeps_final_reveals_after_elimination(self):
        self.engine.state.update(
            round="finished",
            finish_reason="showdown",
            current_player=-1,
            tournament_finished=True,
            tournament_winner="You",
        )
        snapshot = [
            {
                "name": player["name"],
                "hole_cards": list(player["hole_cards"]),
                "hand_rank_name": "High Card",
                "won_chips": 0,
                "score_repr": "(0, [14])",
            }
            for player in self.engine.state["players"]
        ]
        self.engine.state["showdown_results"] = copy.deepcopy(snapshot)
        self.engine.state["showdown_snapshot"] = copy.deepcopy(snapshot)
        self.engine.player_by_name("Alice")["eliminated"] = True
        self.engine.player_by_name("Bob")["eliminated"] = True

        public = public_view(self.engine.state)
        player = player_view(self.engine.state, "You")

        for view in (public, player):
            self.assertIs(view.get("tournament_finished"), True)
            self.assertEqual(view.get("tournament_winner"), "You")
            self.assertEqual(
                [row["name"] for row in view["showdown_results"]],
                ["You", "Alice", "Bob"],
            )
            self.assertTrue(all(
                "hole_cards" in row for row in view["players"]
            ))

    def test_showdown_snapshot_cannot_introduce_an_unknown_participant(self):
        self.engine.state.update(
            round="finished", finish_reason="showdown", current_player=-1
        )
        self.engine.state["showdown_snapshot"] = [{
            "name": "Mallory",
            "hole_cards": ["As", "Ks"],
            "hand_rank_name": "Straight Flush",
            "won_chips": 3000,
            "score_repr": "(8, [14])",
        }]

        view = public_view(self.engine.state)

        self.assertNotIn("showdown_results", view)

    def test_active_round_ignores_stale_showdown_results(self):
        self.engine.state["finish_reason"] = "showdown"
        self.engine.state["showdown_results"] = [
            {
                "name": player["name"],
                "hole_cards": list(player["hole_cards"]),
                "hand_rank_name": "High Card",
                "won_chips": 0,
                "score_repr": "(0, [14])",
            }
            for player in self.engine.state["players"]
        ]
        self.engine.state["showdown_snapshot"] = copy.deepcopy(
            self.engine.state["showdown_results"]
        )

        public = public_view(self.engine.state)
        player = player_view(self.engine.state, "You")

        self.assertEqual(self.engine.state["round"], "preflop")
        self.assertNotEqual(self.engine.state["current_player"], -1)
        self.assertNotIn("showdown_results", public)
        self.assertTrue(all("hole_cards" not in row for row in public["players"]))
        visible = {row["name"]: row.get("hole_cards") for row in player["players"]}
        self.assertEqual(visible["You"], self.engine.player_by_name("You")["hole_cards"])
        self.assertIsNone(visible["Alice"])
        self.assertIsNone(visible["Bob"])

    def test_showdown_reveal_requires_no_current_actor(self):
        self.engine.state.update(round="finished", finish_reason="showdown")
        self.engine.state["showdown_results"] = [
            {
                "name": "Alice",
                "hole_cards": list(self.engine.player_by_name("Alice")["hole_cards"]),
            }
        ]
        self.engine.state["showdown_snapshot"] = copy.deepcopy(
            self.engine.state["showdown_results"]
        )

        view = public_view(self.engine.state)

        self.assertEqual(self.engine.get_current_player_name(), "Alice")
        self.assertNotIn("showdown_results", view)
        self.assertNotIn(
            "hole_cards", next(row for row in view["players"] if row["name"] == "Alice")
        )

    def test_public_payload_excludes_raw_and_private_strategy_fields(self):
        self.engine.player_by_name("Alice").update(
            profile={"volatility": 0.9},
            memory={"You": {"fold_rate": 0.8}},
            decision_trace={"reason": "private"},
        )
        self.engine.state["decision_trace"] = {"Alice": "private"}

        view = public_view(self.engine.state)
        rendered = json.dumps(view)

        for forbidden in (
            "deck",
            "profile",
            "memory",
            "decision_trace",
            "volatility",
            "players_hole_cards",
            "players_current_hands",
            "rng_seed",
            "hand_summaries",
        ):
            self.assertNotIn(forbidden, rendered)

    def test_events_are_allow_listed_and_deep_copied(self):
        self.engine.state["event_log"] = [
            {
                "event_id": 1,
                "type": "street",
                "hand_count": 1,
                "street": "flop",
                "community_cards": ["2s", "3h", "4d"],
                "pot_total": 30,
                "next_player": "Alice",
                "hole_cards": ["As", "Ks"],
                "decision_trace": {"reason": "private"},
            }
        ]

        view = public_view(self.engine.state)
        event = view["events"][0]

        self.assertEqual(
            set(event),
            {
                "event_id",
                "type",
                "hand_count",
                "street",
                "community_cards",
                "pot_total",
                "next_player",
            },
        )
        event["community_cards"].append("5c")
        self.assertEqual(
            self.engine.state["event_log"][0]["community_cards"], ["2s", "3h", "4d"]
        )

    def test_npc_view_adds_only_that_npc_private_fields(self):
        alice = self.engine.player_by_name("Alice")
        bob = self.engine.player_by_name("Bob")
        alice.update(
            profile={"volatility": 0.4},
            memory={"You": {"fold_rate": 0.3}},
            decision_trace={"reason": "private"},
        )
        bob.update(
            profile={"volatility": 0.8},
            memory={"Alice": {"fold_rate": 0.6}},
        )

        view = npc_view(self.engine.state, "Alice")

        self.assertEqual(view["private"]["hole_cards"], alice["hole_cards"])
        self.assertEqual(view["private"]["profile"], alice["profile"])
        self.assertEqual(view["private"]["memory"], alice["memory"])
        self.assertEqual(view["private"]["legal_actions"], self.engine.legal_actions("Alice"))
        self.assertNotIn("decision_trace", view["private"])
        self.assertNotIn("hole_cards", view["players_by_name"]["Bob"])
        rendered = json.dumps(view)
        self.assertNotIn(json.dumps(bob["hole_cards"]), rendered)
        self.assertNotIn("0.8", rendered)

    def test_returned_view_mutation_never_changes_engine_state(self):
        alice = self.engine.player_by_name("Alice")
        alice.update(profile={"nested": {"value": 1}}, memory={"seen": ["You"]})
        self.engine.state["event_log"] = [
            {
                "event_id": 1,
                "type": "street",
                "hand_count": 1,
                "street": "flop",
                "community_cards": ["2s", "3h", "4d"],
                "pot_total": 15,
                "next_player": "Alice",
            }
        ]
        before = copy.deepcopy(self.engine.state)

        player = player_view(self.engine.state, "You")
        npc = npc_view(self.engine.state, "Alice")
        player["players"][0]["hole_cards"].append("JOKER")
        player["events"][0]["community_cards"].append("5c")
        npc["private"]["profile"]["nested"]["value"] = 99
        npc["private"]["memory"]["seen"].append("Bob")
        npc["players_by_name"]["Bob"]["chips"] = -1

        self.assertEqual(self.engine.state, before)

    def test_debug_view_is_an_explicit_deep_copy(self):
        view = debug_view(self.engine.state)

        self.assertEqual(view, self.engine.state)
        self.assertIsNot(view, self.engine.state)
        view["deck"].append("JOKER")
        view["players"][0]["hole_cards"].append("JOKER")
        self.assertNotIn("JOKER", self.engine.state["deck"])
        self.assertNotIn("JOKER", self.engine.state["players"][0]["hole_cards"])

    def test_normal_render_uses_player_view_and_debug_is_explicit(self):
        with redirect_stdout(io.StringIO()) as output:
            self.engine.print_state_json()
        normal = json.loads(output.getvalue())

        self.assertEqual(set(normal), {"public"})
        self.assertEqual(
            next(row for row in normal["public"]["players"] if row["name"] == "You")[
                "hole_cards"
            ],
            self.engine.player_by_name("You")["hole_cards"],
        )
        self.assertNotIn("deck", json.dumps(normal))
        self.assertNotIn(
            json.dumps(self.engine.player_by_name("Alice")["hole_cards"]),
            json.dumps(normal),
        )

        with redirect_stdout(io.StringIO()) as output:
            self.engine.print_state_json(debug=True)
        debug = json.loads(output.getvalue())
        self.assertEqual(set(debug), {"debug"})
        self.assertEqual(debug["debug"]["deck"], self.engine.state["deck"])

    def test_cli_player_named_debug_does_not_enable_debug_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=state_path)
            engine.init_game(["You", "--debug", "Bob"], rng_seed=31)
            self.assertEqual(engine.get_current_player_name(), "--debug")

            environment = dict(os.environ)
            environment["POKER_STATE_FILE"] = str(state_path)
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("poker_engine.py")),
                    "action",
                    "--player",
                    "--debug",
                    "--type",
                    "fold",
                ],
                capture_output=True,
                check=False,
                env=environment,
                text=True,
            )
            explicit_debug_result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("poker_engine.py")),
                    "show",
                    "--debug",
                ],
                capture_output=True,
                check=False,
                env=environment,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        payload = json.loads(result.stdout)
        rendered = json.dumps(payload)
        self.assertEqual(set(payload), {"public"})
        self.assertNotIn("debug", payload)
        self.assertNotIn("deck", rendered)
        self.assertNotIn("players_hole_cards", rendered)
        self.assertNotIn("hand_summaries", rendered)
        self.assertEqual(explicit_debug_result.returncode, 0)
        self.assertEqual(set(json.loads(explicit_debug_result.stdout)), {"debug"})


if __name__ == "__main__":
    unittest.main()
