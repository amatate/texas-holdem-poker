"""Typed action and result contracts for the poker session boundary."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from types import MappingProxyType
from typing import Any, Mapping
import re
import sys

from state_views import player_view


class SessionInputError(ValueError):
    """A retryable error caused by one malformed human poker command."""

    code = "INVALID_INPUT"

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


class SessionCursorError(ValueError):
    """A non-retryable audit cursor that cannot describe the public ledger."""

    code = "INVALID_CURSOR"


PLAYER_SAFE_ENGINE_MESSAGES = {
    "INVALID_STATE": "poker session state is invalid",
    "PERSISTENCE_ERROR": "poker session state could not be persisted",
    "INTERNAL_ERROR": "poker session request failed safely",
}


def _sanitize_engine_failure(
    code: Any,
    message: Any,
    *,
    allow_user_message: bool = False,
) -> tuple[str, str]:
    """Keep only explicitly user-derived text at the player-visible boundary."""
    normalized_code = str(code)
    if allow_user_message and normalized_code == "INVALID_ACTION":
        return normalized_code, str(message)
    if normalized_code not in PLAYER_SAFE_ENGINE_MESSAGES:
        normalized_code = "INTERNAL_ERROR"
    return normalized_code, PLAYER_SAFE_ENGINE_MESSAGES[normalized_code]


class CLIUsageError(ValueError):
    """A retryable command-line shape error that still needs a JSON response."""


class SessionHelpRequested(ValueError):
    """A successful help request whose prose belongs on stderr."""

    def __init__(self, help_text: str) -> None:
        super().__init__("command help was written to stderr")
        self.help_text = help_text


class SessionHelpAction(argparse.Action):
    """Raise instead of letting argparse print prose to stdout and exit."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: Any = argparse.SUPPRESS,
        help: str | None = None,
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            default=default,
            required=False,
            help=help,
        )

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        raise SessionHelpRequested(parser.format_help())


class SessionArgumentParser(argparse.ArgumentParser):
    """Keep argparse diagnostics while preventing its non-JSON early exit."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["add_help"] = False
        super().__init__(*args, **kwargs)
        self.add_argument(
            "-h",
            "--help",
            action=SessionHelpAction,
            help="show command help as a structured response",
        )

    def error(self, message: str) -> None:
        raise CLIUsageError(message)


def _freeze(value: Any) -> Any:
    """Own a recursive snapshot without retaining caller-owned mutable data."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """Convert a snapshot to normal JSON container types."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class HumanAction:
    action: str
    amount: int | None = None


@dataclass(frozen=True)
class SessionResult:
    ok: bool
    public_state: Mapping[str, Any]
    actions_since_cursor: tuple[Mapping[str, Any], ...]
    legal_actions: Mapping[str, Any] | None
    hand_finished: bool
    tournament_finished: bool
    next_hand_started: bool
    cursor: int
    error: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "public_state", _freeze(self.public_state))
        object.__setattr__(self, "actions_since_cursor", _freeze(self.actions_since_cursor))
        object.__setattr__(self, "legal_actions", _freeze(self.legal_actions))
        object.__setattr__(self, "error", _freeze(self.error))

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-safe packet with the stable nine-field schema."""
        payload = {
            "ok": self.ok,
            "public_state": _thaw(self.public_state),
            "actions_since_cursor": _thaw(self.actions_since_cursor),
            "legal_actions": _thaw(self.legal_actions),
            "hand_finished": self.hand_finished,
            "tournament_finished": self.tournament_finished,
            "next_hand_started": self.next_hand_started,
            "cursor": self.cursor,
            "error": _thaw(self.error),
        }
        return json.loads(json.dumps(payload))


def build_session_result(
    *,
    ok: bool,
    public_state: Mapping[str, Any] | None = None,
    actions_since_cursor: tuple[Mapping[str, Any], ...] = (),
    legal_actions: Mapping[str, Any] | None = None,
    hand_finished: bool = False,
    tournament_finished: bool = False,
    next_hand_started: bool = False,
    cursor: int = 0,
    error: Mapping[str, Any] | None = None,
) -> SessionResult:
    """Build the one packet shape used by successful and rejected session steps."""
    return SessionResult(
        ok=ok,
        public_state={} if public_state is None else public_state,
        actions_since_cursor=actions_since_cursor,
        legal_actions=legal_actions,
        hand_finished=hand_finished,
        tournament_finished=tournament_finished,
        next_hand_started=next_hand_started,
        cursor=cursor,
        error=error,
    )


def parse_human_action(text: str) -> HumanAction:
    """Normalize the supported human commands before handing them to the engine."""
    if not isinstance(text, str):
        raise SessionInputError("poker action must be text")

    normalized = " ".join(text.strip().lower().replace("all-in", "all in").split())
    if normalized == "allin":
        normalized = "all in"
    if normalized in {"fold", "check", "call"}:
        return HumanAction(normalized)
    if normalized == "all in":
        return HumanAction("all_in")
    if normalized == "raise":
        raise SessionInputError("raise amount is required")

    match = re.fullmatch(r"raise\s*(0|[1-9]\d*)", normalized)
    if match:
        amount = int(match.group(1))
        if amount <= 0:
            raise SessionInputError("raise amount must be a positive integer")
        return HumanAction("raise", amount)
    if normalized.startswith("raise"):
        raise SessionInputError("raise amount must be a positive integer")
    raise SessionInputError(f"unsupported poker action: {text}")


class PokerSession:
    """Run one complete human-to-human-turn step above the rules engine."""

    MAX_NPC_ACTIONS_PER_HAND = 500
    MAX_AUTO_HANDS_PER_STEP = 100

    def __init__(self, engine: Any, viewer: str = "You") -> None:
        self.engine = engine
        self.viewer = viewer

    @staticmethod
    def _is_hand_finished(state: Mapping[str, Any]) -> bool:
        return state.get("round") in {"finished", "showdown"}

    @staticmethod
    def _latest_event_id(public_state: Mapping[str, Any]) -> int:
        events = public_state.get("events", [])
        if not events:
            return 0
        ids = [event.get("event_id") for event in events]
        if any(type(event_id) is not int or event_id <= 0 for event_id in ids):
            raise RuntimeError("public event ledger contains an invalid event id")
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise RuntimeError("public event ledger is not strictly ordered")
        return ids[-1]

    @classmethod
    def _validate_cursor(
        cls, cursor: int, public_state: Mapping[str, Any]
    ) -> None:
        latest = cls._latest_event_id(public_state)
        if type(cursor) is not int or cursor < 0 or cursor > latest:
            raise SessionCursorError(
                f"cursor must be an integer from 0 through {latest}"
            )

    @staticmethod
    def _legal_actions(public_state: Mapping[str, Any]) -> Mapping[str, Any] | None:
        legal = public_state.get("legal_actions")
        return legal if isinstance(legal, Mapping) else None

    def _public_state(self) -> dict[str, Any]:
        return player_view(self.engine.state, self.viewer)

    def events_after(
        self,
        cursor: int,
        public_state: Mapping[str, Any] | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        """Return every allow-listed public event newer than a valid cursor."""
        state = self._public_state() if public_state is None else public_state
        self._validate_cursor(cursor, state)
        events = tuple(
            event for event in state.get("events", [])
            if event["event_id"] > cursor
        )
        ids = [event["event_id"] for event in events]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise RuntimeError("public event slice is not strictly ordered")
        return events

    def _failure_result(
        self,
        *,
        cursor: int,
        code: str,
        message: str,
        retryable: bool,
        public_state: Mapping[str, Any] | None = None,
        include_new_events: bool = False,
    ) -> SessionResult:
        state = self._public_state() if public_state is None else public_state
        events: tuple[Mapping[str, Any], ...] = ()
        result_cursor = cursor
        if include_new_events:
            events = self.events_after(cursor, state)
            if events:
                result_cursor = events[-1]["event_id"]
        return build_session_result(
            ok=False,
            public_state=state,
            actions_since_cursor=events,
            legal_actions=self._legal_actions(state),
            hand_finished=self._is_hand_finished(state),
            tournament_finished=bool(state.get("tournament_finished", False)),
            cursor=result_cursor,
            error={"code": code, "message": message, "retryable": retryable},
        )

    def _cursor_failure(
        self, cursor: int, public_state: Mapping[str, Any], error: Exception
    ) -> SessionResult:
        return self._failure_result(
            cursor=cursor,
            code="INVALID_CURSOR",
            message=str(error),
            retryable=False,
            public_state=public_state,
        )

    def build_result(
        self,
        cursor: int,
        *,
        hand_finished: bool | None = None,
        next_hand_started: bool = False,
    ) -> SessionResult:
        """Project the current engine state into one complete public packet."""
        state = self._public_state()
        try:
            events = self.events_after(cursor, state)
        except SessionCursorError as error:
            return self._cursor_failure(cursor, state, error)
        result_cursor = events[-1]["event_id"] if events else cursor
        return build_session_result(
            ok=True,
            public_state=state,
            actions_since_cursor=events,
            legal_actions=self._legal_actions(state),
            hand_finished=(
                self._is_hand_finished(state)
                if hand_finished is None else hand_finished
            ),
            tournament_finished=bool(state.get("tournament_finished", False)),
            next_hand_started=next_hand_started,
            cursor=result_cursor,
        )

    def show(self, cursor: int = 0) -> SessionResult:
        """Read the current player projection without advancing play or RNG."""
        return self.build_result(cursor)

    def act(self, text: str, cursor: int = 0) -> SessionResult:
        """Submit one human action, then execute every intervening NPC action."""
        state = self._public_state()
        try:
            self._validate_cursor(cursor, state)
        except SessionCursorError as error:
            return self._cursor_failure(cursor, state, error)

        try:
            human_action = parse_human_action(text)
        except SessionInputError as error:
            return self._failure_result(
                cursor=cursor,
                code=error.code,
                message=str(error),
                retryable=True,
                public_state=state,
            )

        accepted = self.engine.try_action(
            self.viewer,
            human_action.action,
            human_action.amount if human_action.amount is not None else 0,
        )
        if not accepted.get("ok"):
            engine_error = accepted.get("error") or {}
            code, message = _sanitize_engine_failure(
                engine_error.get("code", "INTERNAL_ERROR"),
                engine_error.get("message", "poker action was rejected"),
                allow_user_message=True,
            )
            return self._failure_result(
                cursor=cursor,
                code=code,
                message=message,
                retryable=(
                    code == "INVALID_ACTION"
                    and bool(accepted.get("retryable", False))
                ),
            )
        if (
            human_action.action == "fold"
            and not self.engine.session_preference("continue_after_fold")
        ):
            return self.build_result(cursor)
        return self.run_until_human_or_end(cursor)

    def configure(
        self,
        updates: dict[str, bool],
        cursor: int = 0,
    ) -> SessionResult:
        """Atomically persist supported session preferences without advancing play."""
        state = self._public_state()
        try:
            self._validate_cursor(cursor, state)
        except SessionCursorError as error:
            return self._cursor_failure(cursor, state, error)
        try:
            self.engine.set_session_preferences(updates)
        except Exception as error:
            raw_code = (
                "PERSISTENCE_ERROR"
                if isinstance(error, OSError)
                else getattr(error, "error_code", "INTERNAL_ERROR")
            )
            if raw_code == "INVALID_ACTION":
                code = "INVALID_PREFERENCE"
                message = str(error)
            else:
                code, message = _sanitize_engine_failure(raw_code, error)
            return self._failure_result(
                cursor=cursor,
                code=code,
                message=message,
                retryable=code == "INVALID_PREFERENCE",
            )
        return self.build_result(cursor)

    def _viewer_has_chips(self, state: Mapping[str, Any] | None = None) -> bool:
        view = self._public_state() if state is None else state
        return any(
            player.get("name") == self.viewer and player.get("chips", 0) > 0
            for player in view.get("players", [])
        )

    def _advance_current_hand(self, cursor: int) -> SessionResult | None:
        """Run only the current hand's NPC turns, returning a failure if one occurs."""
        npc_actions = 0
        while not self._is_hand_finished(self.engine.state):
            current_player = self.engine.get_current_player_name()
            if current_player == self.viewer:
                break
            if current_player is None:
                return self._failure_result(
                    cursor=cursor,
                    code="SESSION_STATE_ERROR",
                    message="active poker hand has no current player",
                    retryable=False,
                    include_new_events=True,
                )
            npc_actions += 1
            if npc_actions > self.MAX_NPC_ACTIONS_PER_HAND:
                return self._failure_result(
                    cursor=cursor,
                    code="SESSION_ACTION_LIMIT",
                    message="session exceeded 500 NPC actions in one hand",
                    retryable=False,
                    include_new_events=True,
                )
            try:
                decision, counter = self.engine.choose_npc_action(current_player)
                accepted = self.engine.try_npc_action(
                    current_player, decision, counter
                )
            except Exception:
                return self._failure_result(
                    cursor=cursor,
                    code="NPC_STRATEGY_ERROR",
                    message="NPC strategy could not safely select an action",
                    retryable=False,
                    include_new_events=True,
                )
            if not accepted.get("ok"):
                return self._failure_result(
                    cursor=cursor,
                    code="NPC_STRATEGY_ERROR",
                    message="NPC strategy produced a rejected action",
                    retryable=False,
                    include_new_events=True,
                )
        return None

    def _finalize_completed_hand(self, cursor: int) -> SessionResult | None:
        try:
            self.engine.finalize_completed_hand()
        except Exception as error:
            return self._failure_result(
                cursor=cursor,
                code=getattr(error, "error_code", "INTERNAL_ERROR"),
                message="completed poker hand could not be finalized",
                retryable=False,
                include_new_events=True,
            )
        return None

    def finish_packet_and_maybe_deal(
        self,
        cursor: int = 0,
        *,
        allow_eliminated_deal: bool = False,
        hand_finished_in_packet: bool = True,
    ) -> SessionResult:
        """Auto-deal finished hands until the viewer can act or play must stop."""
        auto_hands_started = 0
        next_hand_started = False
        spectator_mode: bool | None = None

        while True:
            failure = self._finalize_completed_hand(cursor)
            if failure is not None:
                return failure

            finished_state = self._public_state()
            viewer_has_chips = self._viewer_has_chips(finished_state)
            if spectator_mode is None:
                spectator_mode = allow_eliminated_deal and not viewer_has_chips
            if (
                finished_state.get("tournament_finished", False)
                or not self.engine.session_preference("auto_next_hand")
                or (not viewer_has_chips and not spectator_mode)
            ):
                return self.build_result(
                    cursor,
                    hand_finished=True,
                    next_hand_started=next_hand_started,
                )
            if auto_hands_started >= self.MAX_AUTO_HANDS_PER_STEP:
                return self._failure_result(
                    cursor=cursor,
                    code="SESSION_HAND_LIMIT",
                    message=(
                        "session reached the automatic hand limit before "
                        "the viewer could act"
                    ),
                    retryable=False,
                    include_new_events=True,
                )

            completed_hand_count = finished_state.get("hand_count", 0)
            try:
                self.engine.start_next_hand()
            except Exception as error:
                return self._failure_result(
                    cursor=cursor,
                    code=getattr(error, "error_code", "INTERNAL_ERROR"),
                    message="next poker hand could not be started",
                    retryable=False,
                    include_new_events=True,
                )
            if self.engine.state.get("hand_count") != completed_hand_count + 1:
                return self.build_result(
                    cursor,
                    hand_finished=True,
                    next_hand_started=next_hand_started,
                )
            auto_hands_started += 1
            next_hand_started = True

            failure = self._advance_current_hand(cursor)
            if failure is not None:
                return failure
            if not self._is_hand_finished(self.engine.state):
                return self.build_result(
                    cursor,
                    hand_finished=hand_finished_in_packet,
                    next_hand_started=True,
                )

            hand_finished_in_packet = True
            if spectator_mode:
                failure = self._finalize_completed_hand(cursor)
                if failure is not None:
                    return failure
                return self.build_result(
                    cursor,
                    hand_finished=True,
                    next_hand_started=True,
                )

    def resume(self, cursor: int = 0) -> SessionResult:
        """Explicitly resume an interrupted NPC turn or one bounded spectator hand."""
        state = self._public_state()
        try:
            self._validate_cursor(cursor, state)
        except SessionCursorError as error:
            return self._cursor_failure(cursor, state, error)

        if self._is_hand_finished(state):
            finished_after_cursor = any(
                event["type"] == "hand_finished"
                for event in self.events_after(cursor, state)
            )
            return self.finish_packet_and_maybe_deal(
                cursor,
                allow_eliminated_deal=True,
                hand_finished_in_packet=finished_after_cursor,
            )
        if state.get("current_player_name") == self.viewer:
            return self.build_result(cursor)

        spectator_hand = not self._viewer_has_chips(state)
        failure = self._advance_current_hand(cursor)
        if failure is not None:
            return failure
        if self._is_hand_finished(self.engine.state):
            if spectator_hand:
                return self._finish_spectator_hand(cursor)
            return self.finish_packet_and_maybe_deal(
                cursor,
                allow_eliminated_deal=False,
                hand_finished_in_packet=True,
            )
        return self.build_result(cursor)

    def _finish_spectator_hand(self, cursor: int) -> SessionResult:
        failure = self._finalize_completed_hand(cursor)
        if failure is not None:
            return failure
        return self.build_result(cursor, hand_finished=True)

    def run_until_human_or_end(self, cursor: int = 0) -> SessionResult:
        """Advance NPC turns in order until the viewer acts or the hand ends."""
        initial_state = self._public_state()
        try:
            self._validate_cursor(cursor, initial_state)
        except SessionCursorError as error:
            return self._cursor_failure(cursor, initial_state, error)

        failure = self._advance_current_hand(cursor)
        if failure is not None:
            return failure
        if self._is_hand_finished(self.engine.state):
            return self.finish_packet_and_maybe_deal(cursor)
        return self.build_result(cursor)


def _parse_boolean(text: str) -> bool:
    normalized = text.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError("boolean value must be true or false")


def _add_cursor(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cursor", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    """Build the public session command-line interface."""
    parser = SessionArgumentParser(prog="poker_session.py")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--players", required=True)
    init_parser.add_argument("--seed", type=int, required=True)

    act_parser = subparsers.add_parser("act")
    act_parser.add_argument("--input", required=True)
    _add_cursor(act_parser)

    show_parser = subparsers.add_parser("show")
    _add_cursor(show_parser)

    resume_parser = subparsers.add_parser("resume")
    _add_cursor(resume_parser)

    configure_parser = subparsers.add_parser("configure")
    _add_cursor(configure_parser)
    configure_parser.add_argument("--auto-next-hand", type=_parse_boolean)
    configure_parser.add_argument("--continue-after-fold", type=_parse_boolean)
    configure_parser.add_argument("--show-stacks-after-hand", type=_parse_boolean)
    return parser


def _write_packet(result: SessionResult) -> None:
    print(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _empty_failure(
    code: str,
    message: str,
    *,
    retryable: bool,
    cursor: int = 0,
) -> SessionResult:
    return build_session_result(
        ok=False,
        cursor=cursor if type(cursor) is int and cursor >= 0 else 0,
        error={"code": code, "message": message, "retryable": retryable},
    )


def _write_diagnostic(result: SessionResult) -> None:
    if result.error is not None:
        print(str(result.error.get("message", "session request failed")), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Run one session command and emit one authoritative JSON packet."""
    from poker_engine import InvalidStateError, PokerEngine

    try:
        args = build_parser().parse_args(argv)
    except SessionHelpRequested as help_request:
        result = _empty_failure(
            "CLI_HELP", str(help_request), retryable=False
        )
        _write_packet(result)
        print(help_request.help_text, file=sys.stderr, end="")
        return 0
    except CLIUsageError as error:
        result = _empty_failure(
            "CLI_USAGE", str(error), retryable=True
        )
        _write_packet(result)
        _write_diagnostic(result)
        return 2

    engine = PokerEngine()
    try:
        if args.command == "init":
            player_names = [name.strip() for name in args.players.split(",")]
            if not 5 <= len(player_names) <= 8:
                raise CLIUsageError("--players must contain 5 to 8 players")
            if player_names.count("You") != 1:
                raise CLIUsageError("--players must contain You exactly once")
            engine.init_game(
                player_names,
                rng_seed=args.seed,
                deterministic_game_identity=True,
            )
            result = PokerSession(engine, viewer="You").run_until_human_or_end(0)
        else:
            if not engine.state_file.exists():
                result = _empty_failure(
                    "STATE_NOT_FOUND",
                    "poker session state does not exist; run init first",
                    retryable=False,
                    cursor=args.cursor,
                )
                _write_packet(result)
                _write_diagnostic(result)
                return 1
            engine.load_state()
            session = PokerSession(engine, viewer="You")
            if args.command == "act":
                result = session.act(args.input, cursor=args.cursor)
            elif args.command == "show":
                result = session.show(cursor=args.cursor)
            elif args.command == "resume":
                result = session.resume(cursor=args.cursor)
            elif args.command == "configure":
                updates = {
                    key: value
                    for key, value in (
                        ("auto_next_hand", args.auto_next_hand),
                        ("continue_after_fold", args.continue_after_fold),
                        ("show_stacks_after_hand", args.show_stacks_after_hand),
                    )
                    if value is not None
                }
                if not updates:
                    raise CLIUsageError(
                        "configure requires at least one preference option"
                    )
                result = session.configure(updates, cursor=args.cursor)
            else:
                raise CLIUsageError(f"unsupported session command: {args.command}")
    except CLIUsageError as error:
        result = _empty_failure(
            "CLI_USAGE",
            str(error),
            retryable=True,
            cursor=getattr(args, "cursor", 0),
        )
        _write_packet(result)
        _write_diagnostic(result)
        return 2
    except InvalidStateError as error:
        result = _empty_failure(
            "INVALID_STATE",
            PLAYER_SAFE_ENGINE_MESSAGES["INVALID_STATE"],
            retryable=False,
            cursor=getattr(args, "cursor", 0),
        )
        _write_packet(result)
        _write_diagnostic(result)
        return 1
    except OSError:
        result = _empty_failure(
            "PERSISTENCE_ERROR",
            "poker session state could not be read or written",
            retryable=False,
            cursor=getattr(args, "cursor", 0),
        )
        _write_packet(result)
        _write_diagnostic(result)
        return 1
    except Exception:
        result = _empty_failure(
            "INTERNAL_ERROR",
            "poker session command failed safely",
            retryable=False,
            cursor=getattr(args, "cursor", 0),
        )
        _write_packet(result)
        _write_diagnostic(result)
        return 1

    _write_packet(result)
    _write_diagnostic(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
