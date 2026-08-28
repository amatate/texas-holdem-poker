import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("poker_session.py")
ENGINE_SCRIPT = Path(__file__).with_name("poker_engine.py")
TOURNAMENT_NAMES = (
    "You",
    "Alice",
    "Bob",
    "Casey",
    "Robin",
    "Morgan",
    "Drew",
    "Evan",
)


class TournamentReplayError(AssertionError):
    """A tournament failure with a retained replay artifact."""

    def __init__(self, *, seed, hand, cursor, state_path, cause):
        self.seed = seed
        self.hand = hand
        self.cursor = cursor
        self.state_path = str(state_path)
        super().__init__(
            f"tournament driver failed ({type(cause).__name__}); "
            f"seed={seed}, hand={hand}, cursor={cursor}, path={state_path}"
        )


def deterministic_human_action(packet):
    """Choose only from the player-safe legal action object."""
    legal = packet.get("legal_actions") or {}
    actions = legal.get("actions", [])
    for preferred in ("all_in", "call", "check", "fold"):
        if preferred in actions:
            return "all in" if preferred == "all_in" else preferred
    if "raise" in actions:
        return f"raise {legal['min_raise_to']}"
    raise AssertionError(f"human turn has no supported legal action: {legal!r}")


def run_autonomous_tournament(*, state_path, player_count, seed):
    """Finish one real session tournament without bypassing session actions."""
    from poker_engine import PokerEngine
    from poker_session import PokerSession

    engine = PokerEngine(state_file=state_path)
    engine.init_game(
        TOURNAMENT_NAMES[:player_count],
        start_chips=1000,
        rng_seed=seed,
        deterministic_game_identity=True,
    )
    session = PokerSession(engine, viewer="You")
    result = session.run_until_human_or_end(cursor=0)
    cursor = result.cursor
    action_count = sum(
        event["type"] == "action" for event in result.actions_since_cursor
    )
    invariant_failures = []
    iterations = 0

    while True:
        iterations += 1
        packet = result.to_dict()
        state = packet["public_state"]
        context = (
            f"seed={seed}, hand={state.get('hand_count')}, cursor={cursor}, "
            f"path={state_path}"
        )
        if not packet["ok"]:
            invariant_failures.append(f"session failure ({context}): {packet['error']}")
            break
        visible_total = (
            sum(player["chips"] for player in state.get("players", []))
            + state.get("pot_total", 0)
        )
        if visible_total != player_count * 1000:
            invariant_failures.append(
                f"chip total {visible_total} != {player_count * 1000} ({context})"
            )
            break
        if packet["tournament_finished"]:
            break
        if action_count >= 100_000 or iterations >= 100_000:
            invariant_failures.append(f"action/iteration limit exceeded ({context})")
            break

        if packet["legal_actions"] is not None:
            result = session.act(deterministic_human_action(packet), cursor=cursor)
        else:
            result = session.resume(cursor=cursor)
        action_count += sum(
            event["type"] == "action" for event in result.actions_since_cursor
        )
        cursor = result.cursor

    final_state = result.to_dict()["public_state"]
    return {
        "action_count": action_count,
        "final_chip_total": sum(
            player["chips"] for player in final_state.get("players", [])
        ) + final_state.get("pot_total", 0),
        "hand_count": final_state.get("hand_count", 0),
        "remaining_players": sum(
            player["chips"] > 0 for player in final_state.get("players", [])
        ),
        "invariant_failures": invariant_failures,
        "cursor": cursor,
        "state_path": str(state_path),
    }


def _tournament_replay_position(state_path):
    if not state_path.exists():
        return 0, 0
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return 0, 0
    hand = state.get("hand_count", 0)
    if type(hand) is not int or hand < 0:
        hand = 0
    event_ids = [
        event.get("event_id")
        for event in state.get("event_log", [])
        if isinstance(event, dict) and type(event.get("event_id")) is int
    ]
    return hand, max(event_ids, default=0)


def _retain_tournament_artifact(source_directory, state_path, artifact_root):
    root = (
        Path(artifact_root)
        if artifact_root is not None
        else Path(tempfile.gettempdir()) / "poker-session-failures"
    )
    root.mkdir(parents=True, exist_ok=True)
    retained_directory = Path(
        tempfile.mkdtemp(prefix="tournament-failure-", dir=root)
    )
    shutil.copytree(source_directory, retained_directory, dirs_exist_ok=True)
    retained_state = retained_directory / state_path.name
    return retained_state if retained_state.exists() else retained_directory


def run_tournament_smoke(*, player_count, seed, artifact_root=None):
    """Clean successful scratch state and retain every failed driver state."""
    with tempfile.TemporaryDirectory(prefix="poker-session-smoke-") as directory:
        source_directory = Path(directory)
        state_path = source_directory / f"tournament-{player_count}.json"
        try:
            result = run_autonomous_tournament(
                state_path=state_path,
                player_count=player_count,
                seed=seed,
            )
            acceptance_failures = list(result["invariant_failures"])
            if result["action_count"] >= 100_000:
                acceptance_failures.append("action limit reached")
            if result["final_chip_total"] != player_count * 1000:
                acceptance_failures.append("final chip total mismatch")
            if result["remaining_players"] != 1:
                acceptance_failures.append("tournament did not finish with one survivor")
            if acceptance_failures:
                raise AssertionError("; ".join(acceptance_failures))
            return result
        except Exception as error:
            hand, cursor = _tournament_replay_position(state_path)
            retained_path = _retain_tournament_artifact(
                source_directory,
                state_path,
                artifact_root,
            )
            raise TournamentReplayError(
                seed=seed,
                hand=hand,
                cursor=cursor,
                state_path=retained_path,
                cause=error,
            ) from error


class SessionCLITestCase(unittest.TestCase):
    def run_cli(self, state_file, *args, script=SCRIPT):
        env = {**os.environ, "POKER_STATE_FILE": str(state_file)}
        return subprocess.run(
            [sys.executable, str(script), *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def parse_single_json(self, completed):
        lines = completed.stdout.splitlines()
        self.assertEqual(
            len(lines),
            1,
            msg=f"stdout must contain exactly one JSON object: {completed.stdout!r}",
        )
        payload = json.loads(lines[0])
        self.assertIs(type(payload), dict)
        return payload


class TestSessionCLI(SessionCLITestCase):
    def test_top_level_and_subcommand_help_keep_stdout_as_one_json_packet(self):
        """Catches argparse help printing prose to stdout and exiting outside the JSON contract."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "unused.json"
            for args in (("--help",), ("act", "--help")):
                with self.subTest(args=args):
                    completed = self.run_cli(state_file, *args)
                    packet = self.parse_single_json(completed)
                    self.assertEqual(completed.returncode, 0)
                    self.assertFalse(packet["ok"])
                    self.assertEqual(packet["error"]["code"], "CLI_HELP")
                    self.assertFalse(packet["error"]["retryable"])
                    self.assertIn("usage:", completed.stderr.lower())

    def test_init_rejects_four_and_nine_players_without_creating_or_overwriting_state(self):
        """Catches session init accepting an out-of-contract table or touching its state file."""
        invalid_tables = (
            "You,Alice,Bob,Casey",
            "You,Alice,Bob,Casey,Robin,Morgan,Drew,Evan,Fran",
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, players in enumerate(invalid_tables):
                with self.subTest(players=players, existing=False):
                    state_file = Path(directory) / f"missing-{index}.json"
                    completed = self.run_cli(
                        state_file,
                        "init",
                        "--players",
                        players,
                        "--seed",
                        "140",
                    )
                    packet = self.parse_single_json(completed)
                    self.assertEqual(completed.returncode, 2)
                    self.assertFalse(packet["ok"])
                    self.assertEqual(packet["error"]["code"], "CLI_USAGE")
                    self.assertTrue(packet["error"]["retryable"])
                    self.assertFalse(state_file.exists())

                with self.subTest(players=players, existing=True):
                    state_file = Path(directory) / f"existing-{index}.json"
                    sentinel = b"existing session must not be overwritten"
                    state_file.write_bytes(sentinel)
                    completed = self.run_cli(
                        state_file,
                        "init",
                        "--players",
                        players,
                        "--seed",
                        "140",
                    )
                    packet = self.parse_single_json(completed)
                    self.assertEqual(completed.returncode, 2)
                    self.assertEqual(packet["error"]["code"], "CLI_USAGE")
                    self.assertEqual(state_file.read_bytes(), sentinel)

    def test_init_emits_one_player_safe_packet_after_running_npcs(self):
        """Catches session init omitting JSON, leaking private state, or stopping on an NPC."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"

            completed = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "141",
            )

            packet = self.parse_single_json(completed)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(packet["ok"])
            self.assertTrue(state_file.exists())
            self.assertTrue(
                packet["tournament_finished"]
                or packet["hand_finished"]
                or packet["public_state"]["current_player_name"] == "You"
            )
            encoded = completed.stdout
            for private_field in (
                '"profile"',
                '"memory"',
                '"decision_traces"',
                '"deck"',
                '"rng_seed"',
                '"strategy_rng_counter"',
            ):
                self.assertNotIn(private_field, encoded)

    def test_show_is_read_only_and_act_returns_the_complete_public_delta(self):
        """Catches show consuming RNG/state or act bypassing the complete session packet."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            initialized = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "143",
            )
            first = self.parse_single_json(initialized)
            before_show = state_file.read_bytes()

            shown = self.run_cli(
                state_file, "show", "--cursor", str(first["cursor"])
            )

            show_packet = self.parse_single_json(shown)
            self.assertEqual(shown.returncode, 0, shown.stderr)
            self.assertEqual(state_file.read_bytes(), before_show)
            self.assertEqual(show_packet["actions_since_cursor"], [])
            self.assertEqual(show_packet["cursor"], first["cursor"])

            actions = show_packet["legal_actions"]["actions"]
            action = "call" if "call" in actions else "check"
            acted = self.run_cli(
                state_file,
                "act",
                "--input",
                action,
                "--cursor",
                str(show_packet["cursor"]),
            )

            action_packet = self.parse_single_json(acted)
            self.assertEqual(acted.returncode, 0, acted.stderr)
            self.assertTrue(action_packet["ok"])
            event_ids = [
                event["event_id"]
                for event in action_packet["actions_since_cursor"]
            ]
            self.assertEqual(
                event_ids,
                list(range(show_packet["cursor"] + 1, action_packet["cursor"] + 1)),
            )
            self.assertTrue(
                action_packet["hand_finished"]
                or action_packet["tournament_finished"]
                or action_packet["public_state"]["current_player_name"] == "You"
            )

    def test_configure_and_resume_persist_exact_booleans_and_advance_a_folded_hand(self):
        """Catches CLI preferences being truthy strings or resume failing to recover NPC play."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            initialized = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "144",
            )
            first = self.parse_single_json(initialized)

            configured = self.run_cli(
                state_file,
                "configure",
                "--continue-after-fold",
                "false",
                "--auto-next-hand",
                "false",
                "--show-stacks-after-hand",
                "false",
                "--cursor",
                str(first["cursor"]),
            )
            configured_packet = self.parse_single_json(configured)
            self.assertEqual(configured.returncode, 0, configured.stderr)
            self.assertEqual(
                configured_packet["public_state"]["session_preferences"],
                {
                    "auto_next_hand": False,
                    "continue_after_fold": False,
                    "show_stacks_after_hand": False,
                },
            )

            folded = self.run_cli(
                state_file,
                "act",
                "--input",
                "fold",
                "--cursor",
                str(configured_packet["cursor"]),
            )
            folded_packet = self.parse_single_json(folded)
            self.assertEqual(folded.returncode, 0, folded.stderr)
            self.assertFalse(folded_packet["hand_finished"])
            self.assertNotEqual(
                folded_packet["public_state"]["current_player_name"], "You"
            )

            resumed = self.run_cli(
                state_file,
                "resume",
                "--cursor",
                str(folded_packet["cursor"]),
            )
            resumed_packet = self.parse_single_json(resumed)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertTrue(resumed_packet["ok"])
            self.assertTrue(resumed_packet["hand_finished"])
            self.assertTrue(any(
                event["type"] == "action" and event["player"] != "You"
                for event in resumed_packet["actions_since_cursor"]
            ))

    def test_invalid_boolean_and_cursor_emit_retry_contract_without_rewriting_state(self):
        """Catches CLI parse/cursor errors printing non-JSON or partially persisting state."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            initialized = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "145",
            )
            first = self.parse_single_json(initialized)
            before = state_file.read_bytes()

            malformed = self.run_cli(
                state_file,
                "configure",
                "--auto-next-hand",
                "maybe",
                "--cursor",
                str(first["cursor"]),
            )
            malformed_packet = self.parse_single_json(malformed)
            self.assertEqual(malformed.returncode, 2)
            self.assertEqual(malformed_packet["error"]["code"], "CLI_USAGE")
            self.assertTrue(malformed_packet["error"]["retryable"])
            self.assertNotEqual(malformed.stderr, "")
            self.assertEqual(state_file.read_bytes(), before)

            bad_cursor = self.run_cli(
                state_file,
                "show",
                "--cursor",
                str(first["cursor"] + 100),
            )
            cursor_packet = self.parse_single_json(bad_cursor)
            self.assertEqual(bad_cursor.returncode, 1)
            self.assertEqual(cursor_packet["error"]["code"], "INVALID_CURSOR")
            self.assertFalse(cursor_packet["error"]["retryable"])
            self.assertEqual(state_file.read_bytes(), before)

    def test_invalid_cursor_recovers_with_last_valid_cursor_or_rebuilds_from_zero(self):
        """Characterizes read-only recovery without adopting the echoed invalid cursor."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            initialized = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "147",
            )
            first = self.parse_single_json(initialized)
            self.assertEqual(initialized.returncode, 0, initialized.stderr)
            self.assertGreater(first["cursor"], 0)
            last_valid_cursor = first["cursor"]
            before = state_file.read_bytes()

            invalid_value = last_valid_cursor + 100
            rejected = self.run_cli(
                state_file,
                "show",
                "--cursor",
                str(invalid_value),
            )
            rejected_packet = self.parse_single_json(rejected)
            self.assertEqual(rejected.returncode, 1)
            self.assertEqual(rejected_packet["error"]["code"], "INVALID_CURSOR")
            self.assertEqual(rejected_packet["cursor"], invalid_value)

            resumed = self.run_cli(
                state_file,
                "show",
                "--cursor",
                str(last_valid_cursor),
            )
            resumed_packet = self.parse_single_json(resumed)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertTrue(resumed_packet["ok"])
            self.assertEqual(resumed_packet["cursor"], last_valid_cursor)
            self.assertEqual(resumed_packet["actions_since_cursor"], [])

            rebuilt = self.run_cli(state_file, "show", "--cursor", "0")
            rebuilt_packet = self.parse_single_json(rebuilt)
            self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
            self.assertEqual(
                [event["event_id"] for event in rebuilt_packet["actions_since_cursor"]],
                list(range(1, last_valid_cursor + 1)),
            )
            self.assertEqual(rebuilt_packet["cursor"], last_valid_cursor)
            self.assertEqual(state_file.read_bytes(), before)

    def test_missing_state_is_one_nonretryable_player_safe_error(self):
        """Catches load failures becoming tracebacks, empty stdout, or raw-state output."""
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "missing.json"

            completed = self.run_cli(state_file, "show", "--cursor", "0")

            packet = self.parse_single_json(completed)
            self.assertEqual(completed.returncode, 1)
            self.assertEqual(packet["error"]["code"], "STATE_NOT_FOUND")
            self.assertFalse(packet["error"]["retryable"])
            self.assertEqual(packet["public_state"], {})
            self.assertNotIn("Traceback", completed.stderr)

    def test_invalid_saved_state_does_not_echo_internal_field_values(self):
        """Catches load validation reflecting raw state values into CLI stdout or stderr."""
        from poker_engine import PokerEngine

        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            engine = PokerEngine(state_file=state_file)
            engine.init_game(["You", "Alice"], rng_seed=146)
            raw_state = json.loads(state_file.read_text(encoding="utf-8"))
            secret = "PRIVATE_TOKEN_/Users/operator/poker-state.json"
            raw_state["deck"][0] = secret
            state_file.write_text(json.dumps(raw_state), encoding="utf-8")
            before = state_file.read_bytes()

            completed = self.run_cli(state_file, "show", "--cursor", "0")

            packet = self.parse_single_json(completed)
            self.assertEqual(completed.returncode, 1)
            self.assertEqual(packet["error"]["code"], "INVALID_STATE")
            self.assertEqual(packet["cursor"], 0)
            self.assertEqual(packet["actions_since_cursor"], [])
            self.assertEqual(packet["public_state"], {})
            self.assertNotIn(secret, completed.stdout + completed.stderr)
            self.assertNotIn("/Users/operator", completed.stdout + completed.stderr)
            self.assertEqual(state_file.read_bytes(), before)

    def test_same_seed_players_and_action_script_replay_byte_identically(self):
        """Catches random game identity perturbing cards, NPC choices, and output bytes."""
        def replay_snapshot(raw_state):
            summaries = raw_state["hand_summaries"]
            return {
                "events": raw_state["event_log"],
                "community_cards": [row["community_cards"] for row in summaries],
                "payouts": [row["gross_payouts"] for row in summaries],
                "end_stacks": [row["final_stacks"] for row in summaries],
                "profiles": {
                    player["name"]: player["profile"]
                    for player in raw_state["players"]
                    if player["name"] != "You"
                },
                "decision_sequence": {
                    player["name"]: [
                        {
                            "action": trace["action"],
                            "amount": trace["amount"],
                            "hand_count": trace["hand_count"],
                            "street": trace["street"],
                            "strategy_rng_counter": trace["strategy_rng_counter"],
                        }
                        for trace in player["decision_traces"]
                    ]
                    for player in raw_state["players"]
                    if player["name"] != "You"
                },
            }

        def run_scripted_game(directory):
            state_file = Path(directory) / "game.json"
            outputs = []
            initialized = self.run_cli(
                state_file,
                "init",
                "--players",
                "You,Alice,Bob,Casey,Robin",
                "--seed",
                "142",
            )
            first = self.parse_single_json(initialized)
            self.assertEqual(initialized.returncode, 0, initialized.stderr)
            outputs.append(initialized.stdout.encode("utf-8"))

            acted = self.run_cli(
                state_file,
                "act",
                "--input",
                "all in",
                "--cursor",
                str(first["cursor"]),
            )
            second = self.parse_single_json(acted)
            self.assertEqual(acted.returncode, 0, acted.stderr)
            self.assertTrue(second["ok"])
            outputs.append(acted.stdout.encode("utf-8"))
            state_bytes = state_file.read_bytes()
            raw_state = json.loads(state_bytes)
            return {
                "outputs": outputs,
                "state_bytes": state_bytes,
                "packets": [first, second],
                "snapshot": replay_snapshot(raw_state),
            }

        with (
            tempfile.TemporaryDirectory() as first_dir,
            tempfile.TemporaryDirectory() as second_dir,
        ):
            first_run = run_scripted_game(first_dir)
            second_run = run_scripted_game(second_dir)

        self.assertEqual(first_run["outputs"], second_run["outputs"])
        self.assertEqual(first_run["state_bytes"], second_run["state_bytes"])
        self.assertEqual(first_run["packets"], second_run["packets"])
        self.assertEqual(first_run["snapshot"], second_run["snapshot"])
        self.assertGreaterEqual(len(first_run["snapshot"]["events"]), 1)
        self.assertGreaterEqual(len(first_run["snapshot"]["community_cards"]), 1)
        self.assertTrue(first_run["snapshot"]["profiles"])
        self.assertTrue(any(
            traces
            for traces in first_run["snapshot"]["decision_sequence"].values()
        ))


class TestEngineIdentityCompatibility(SessionCLITestCase):
    def test_engine_can_own_a_deterministic_identity_for_session_replay(self):
        """Catches replay identity being derived outside the authoritative engine."""
        from poker_engine import PokerEngine

        with tempfile.TemporaryDirectory() as directory:
            first = PokerEngine(state_file=Path(directory) / "first.json")
            second = PokerEngine(state_file=Path(directory) / "second.json")
            first.init_game(
                ["You", "Alice", "Bob"],
                rng_seed=142,
                deterministic_game_identity=True,
            )
            second.init_game(
                ["You", "Alice", "Bob"],
                rng_seed=142,
                deterministic_game_identity=True,
            )

            self.assertEqual(first.state["game_id"], second.state["game_id"])
            first_bytes = first.state_file.read_bytes()
            self.assertEqual(first_bytes, second.state_file.read_bytes())
            self.assertGreater(len(first_bytes), 0)

    def test_default_engine_identity_remains_random_and_legacy_cli_still_runs(self):
        """Catches deterministic session identity changing default engine/legacy behavior."""
        from poker_engine import PokerEngine

        with tempfile.TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.json"
            second_path = Path(directory) / "second.json"
            first = PokerEngine(state_file=first_path)
            second = PokerEngine(state_file=second_path)
            first.init_game(["You", "Alice"], rng_seed=17)
            second.init_game(["You", "Alice"], rng_seed=17)
            self.assertNotEqual(first.state["game_id"], second.state["game_id"])

            legacy_init = self.run_cli(
                first_path,
                "init",
                "--players",
                "You,Alice",
                "--seed",
                "18",
                script=ENGINE_SCRIPT,
            )
            self.assertEqual(legacy_init.returncode, 0, legacy_init.stderr)
            self.assertIn("public", json.loads(legacy_init.stdout))

            legacy_show = self.run_cli(first_path, "show", script=ENGINE_SCRIPT)
            self.assertEqual(legacy_show.returncode, 0, legacy_show.stderr)
            self.assertIn("public", json.loads(legacy_show.stdout))


class TestSessionErrorPrivacy(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.state_file = Path(self.temporary_directory.name) / "game.json"

    def make_session(self):
        from poker_engine import PokerEngine
        from poker_session import PokerSession

        engine = PokerEngine(state_file=self.state_file)
        engine.init_game(
            ["You", "Alice"],
            rng_seed=147,
            dealer_button=0,
            deterministic_game_identity=True,
        )
        self.assertEqual(engine.get_current_player_name(), "You")
        return engine, PokerSession(engine, viewer="You")

    def test_action_save_failure_is_sanitized_and_preserves_cursor_events_and_state(self):
        """Catches persistence paths/tokens escaping through try_action error messages."""
        engine, session = self.make_session()
        before_state = copy.deepcopy(engine.state)
        before_file = self.state_file.read_bytes()
        secret = "SAVE_TOKEN_/Users/operator/private-game.json"

        with patch.object(
            engine,
            "save_state_atomic",
            side_effect=OSError(secret),
        ):
            result = session.act("call", cursor=0)

        payload = json.dumps(result.to_dict(), sort_keys=True)
        self.assertFalse(result.ok)
        self.assertEqual(result.error["code"], "PERSISTENCE_ERROR")
        self.assertFalse(result.error["retryable"])
        self.assertNotIn(secret, payload)
        self.assertNotIn("/Users/operator", payload)
        self.assertEqual(result.cursor, 0)
        self.assertEqual(result.actions_since_cursor, ())
        self.assertEqual(engine.state, before_state)
        self.assertEqual(self.state_file.read_bytes(), before_file)

    def test_configure_sanitizes_persistence_and_unknown_exceptions(self):
        """Catches configure reflecting persistence or internal exception details."""
        engine, session = self.make_session()
        before_state = copy.deepcopy(engine.state)
        before_file = self.state_file.read_bytes()
        cases = (
            (
                OSError("PERSIST_TOKEN_/Users/operator/preferences.json"),
                "PERSISTENCE_ERROR",
            ),
            (RuntimeError("INTERNAL_TOKEN_hidden_field"), "INTERNAL_ERROR"),
        )

        for error, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                with patch.object(
                    engine,
                    "set_session_preferences",
                    side_effect=error,
                ):
                    result = session.configure({"auto_next_hand": False}, cursor=0)

                payload = json.dumps(result.to_dict(), sort_keys=True)
                self.assertFalse(result.ok)
                self.assertEqual(result.error["code"], expected_code)
                self.assertFalse(result.error["retryable"])
                self.assertNotIn("TOKEN", payload)
                self.assertNotIn("/Users/operator", payload)
                self.assertEqual(result.cursor, 0)
                self.assertEqual(result.actions_since_cursor, ())
                self.assertEqual(engine.state, before_state)
                self.assertEqual(self.state_file.read_bytes(), before_file)


class TestTournamentSmoke(unittest.TestCase):
    def test_success_cleans_scratch_but_driver_failure_retains_replayable_state(self):
        """Catches temporary cleanup deleting the only state for a loop exception."""
        success = run_tournament_smoke(player_count=5, seed=505)
        self.assertFalse(Path(success["state_path"]).exists())

        with tempfile.TemporaryDirectory() as artifact_directory:
            artifact_root = Path(artifact_directory)
            module = sys.modules[__name__]
            with patch.object(
                module,
                "deterministic_human_action",
                side_effect=RuntimeError("driver loop exploded"),
            ):
                try:
                    with self.assertRaises(TournamentReplayError) as captured:
                        run_tournament_smoke(
                            player_count=6,
                            seed=506,
                            artifact_root=artifact_root,
                        )
                except RuntimeError as error:
                    self.fail(f"driver exception escaped without replay context: {error}")

            error = captured.exception
            replay_path = Path(error.state_path)
            self.assertTrue(replay_path.exists())
            self.assertTrue(replay_path.is_file())
            self.assertEqual(replay_path.parent.parent, artifact_root)
            context = str(error)
            for fragment in ("seed=506", "hand=", "cursor=", "path="):
                self.assertIn(fragment, context)
            retained_state = json.loads(replay_path.read_text(encoding="utf-8"))
            self.assertEqual(retained_state["rng_seed"], 506)

    def test_seeded_five_to_eight_player_tournaments_finish_without_stall_or_chip_loss(self):
        """Catches session stalls, spectator dead ends, chip loss, or multiple survivors."""
        for player_count in range(5, 9):
            seed = 500 + player_count
            with self.subTest(player_count=player_count, seed=seed):
                result = run_tournament_smoke(
                    player_count=player_count,
                    seed=seed,
                )
                failure_context = (
                    f"seed={seed}, hand={result['hand_count']}, "
                    f"cursor={result['cursor']}, path={result['state_path']}"
                )
                self.assertLess(result["action_count"], 100_000, failure_context)
                self.assertEqual(
                    result["final_chip_total"],
                    player_count * 1000,
                    failure_context,
                )
                self.assertEqual(result["remaining_players"], 1, failure_context)
                self.assertEqual(result["invariant_failures"], [], failure_context)


if __name__ == "__main__":
    unittest.main()
