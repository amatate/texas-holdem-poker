"""Typed action and result contracts for the poker session boundary."""

from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Any, Mapping
import re


class SessionInputError(ValueError):
    """A retryable error caused by one malformed human poker command."""

    code = "INVALID_INPUT"

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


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
