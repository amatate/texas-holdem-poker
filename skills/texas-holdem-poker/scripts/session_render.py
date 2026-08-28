"""Pure, allow-listed text rendering for public poker session packets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from poker_engine import EVENT_SCHEMA_VERSION, PUBLIC_EVENT_FIELDS, SCHEMA_VERSION


class SessionRenderError(ValueError):
    """Raised when a packet cannot be rendered without misleading the viewer."""


ACTION_LABELS = {
    "fold": "folds",
    "check": "checks",
    "call": "calls",
    "raise": "raises",
    "all_in_call": "calls all-in",
    "all_in_raise_short": "raises all-in (short)",
    "all_in_raise": "raises all-in",
}

STREET_LABELS = {
    "preflop": "Preflop",
    "flop": "Flop",
    "turn": "Turn",
    "river": "River",
    "showdown": "Showdown",
    "finished": "Finished",
}


def _packet_dict(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        packet = to_dict()
        if isinstance(packet, Mapping):
            return packet
    raise TypeError("session result must be a SessionResult or detached mapping")


def _required(event: Mapping[str, Any], *fields: str) -> None:
    missing = [field for field in fields if field not in event]
    if missing:
        event_type = event.get("type", "unknown")
        raise SessionRenderError(
            f"{event_type} event is missing render fields: {', '.join(missing)}"
        )


def _event_prefix(event: Mapping[str, Any]) -> str:
    hand_count = event.get("hand_count")
    hand = f" [Hand {hand_count}]" if type(hand_count) is int else ""
    return f"#{event['event_id']}{hand}"


def _validate_event_slice(events: Sequence[Any], cursor: Any) -> None:
    ids = []
    hand_counts = []
    for event in events:
        if not isinstance(event, Mapping):
            raise SessionRenderError("public event slice contains a non-object event")
        event_id = event.get("event_id")
        if type(event_id) is not int or event_id <= 0:
            raise SessionRenderError("public event ids must be positive integers")
        ids.append(event_id)
        hand_count = event.get("hand_count")
        if hand_count is not None:
            if type(hand_count) is not int or hand_count <= 0:
                raise SessionRenderError(
                    "public event hand counts must be positive integers"
                )
            hand_counts.append(hand_count)
    if any(right != left + 1 for left, right in zip(ids, ids[1:])):
        raise SessionRenderError(
            "public event ids must be strictly increasing without duplicates or gaps"
        )
    if ids and cursor != ids[-1]:
        raise SessionRenderError("packet cursor does not match its final public event")
    if type(cursor) is not int or cursor < 0:
        raise SessionRenderError("packet cursor must be a nonnegative integer")
    if hand_counts != sorted(hand_counts):
        raise SessionRenderError("public event hand counts must not decrease")


def _render_action(event: Mapping[str, Any]) -> str:
    _required(
        event,
        "player",
        "action",
        "amount_added",
        "street_total",
        "pot_total",
        "stack_after",
    )
    action = str(event["action"])
    label = ACTION_LABELS.get(action, action.replace("_", " "))
    if action in {"raise", "all_in_raise_short", "all_in_raise"}:
        label = f"{label} to {event['street_total']}"
    return (
        f"{_event_prefix(event)} {event['player']} {label} — "
        f"added {event['amount_added']}, street total {event['street_total']}, "
        f"pot {event['pot_total']}, stack {event['stack_after']}"
    )


def _render_street(event: Mapping[str, Any]) -> str:
    _required(event, "street", "community_cards", "pot_total")
    street = STREET_LABELS.get(
        str(event["street"]), str(event["street"]).replace("_", " ").title()
    )
    cards = " ".join(str(card) for card in event["community_cards"]) or "—"
    return f"{_event_prefix(event)} {street}: {cards} — pot {event['pot_total']}"


def _render_uncalled_return(event: Mapping[str, Any]) -> str:
    _required(event, "player", "amount", "stack_after", "pot_total")
    return (
        f"{_event_prefix(event)} Uncalled return: {event['player']} "
        f"+{event['amount']} — stack {event['stack_after']}, "
        f"remaining pot {event['pot_total']}"
    )


def _render_showdown_player(event: Mapping[str, Any]) -> str:
    _required(event, "player", "hand_rank_name")
    if event.get("event_schema_version") is None and "hole_cards" not in event:
        return (
            f"{_event_prefix(event)} Showdown: {event['player']} — "
            f"{event['hand_rank_name']}; settlement snapshot unavailable (legacy event)"
        )
    _required(
        event,
        "hole_cards",
        "gross_payout",
        "invested",
        "uncalled_return",
        "net_result",
    )
    cards = " ".join(str(card) for card in event["hole_cards"])
    net = int(event["net_result"])
    return (
        f"{_event_prefix(event)} Showdown: {event['player']} [{cards}] — "
        f"{event['hand_rank_name']}; gross {event['gross_payout']}, "
        f"invested {event['invested']}, uncalled {event['uncalled_return']}, "
        f"net {net:+d}"
    )


def _render_pot_award(event: Mapping[str, Any]) -> str:
    _required(event, "player", "amount", "stack_after", "pot_total")
    return (
        f"{_event_prefix(event)} Pot award: {event['player']} +{event['amount']} — "
        f"stack {event['stack_after']}, remaining pot {event['pot_total']}"
    )


def _show_end_stacks(packet: Mapping[str, Any]) -> bool:
    state = packet.get("public_state")
    if not isinstance(state, Mapping):
        return True
    preferences = state.get("session_preferences")
    if not isinstance(preferences, Mapping):
        return True
    return preferences.get("show_stacks_after_hand", True) is not False


def _render_hand_finished(
    event: Mapping[str, Any], *, show_end_stacks: bool
) -> list[str]:
    _required(event, "winners", "pot_total")
    winners = ", ".join(str(name) for name in event["winners"]) or "none"
    lines = [f"{_event_prefix(event)} Hand finished — winners: {winners}"]
    if show_end_stacks:
        if event.get("event_schema_version") is None and "end_stacks" not in event:
            lines.append("Stacks: unavailable (legacy event)")
        else:
            _required(event, "end_stacks")
            end_stacks = event["end_stacks"]
            if not isinstance(end_stacks, Mapping):
                raise SessionRenderError("hand_finished end_stacks must be an object")
            stacks = " | ".join(
                f"{name} {chips}" for name, chips in end_stacks.items()
            )
            lines.append(f"Stacks: {stacks}")
    return lines


def _render_event(
    event: Mapping[str, Any], *, show_end_stacks: bool
) -> list[str]:
    event_type = event.get("type")
    version = event.get("event_schema_version")
    if version not in (None, EVENT_SCHEMA_VERSION) or event_type not in PUBLIC_EVENT_FIELDS:
        return [
            f"#{event['event_id']} [Unsupported public event: "
            f"type={event_type}, version={version}]"
        ]
    if event_type == "action":
        return [_render_action(event)]
    if event_type == "street":
        return [_render_street(event)]
    if event_type == "uncalled_return":
        return [_render_uncalled_return(event)]
    if event_type == "showdown_player":
        return [_render_showdown_player(event)]
    if event_type == "pot_award":
        return [_render_pot_award(event)]
    if event_type == "hand_finished":
        return _render_hand_finished(event, show_end_stacks=show_end_stacks)
    if event_type == "elimination":
        _required(event, "player")
        return [f"{_event_prefix(event)} Eliminated: {event['player']}"]
    if event_type == "tournament_finished":
        _required(event, "winner")
        return [f"{_event_prefix(event)} Tournament winner: {event['winner']}"]
    raise AssertionError("allow-listed event has no renderer")


def _render_legal_actions(legal_actions: Any) -> str | None:
    if not isinstance(legal_actions, Mapping):
        return None
    actions = legal_actions.get("actions")
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise SessionRenderError("legal_actions.actions must be a sequence")
    parts = ["Legal actions: " + ", ".join(str(action) for action in actions)]
    if type(legal_actions.get("to_call")) is int:
        parts.append(f"to call {legal_actions['to_call']}")
    action_names = set(actions)
    min_raise_to = legal_actions.get("min_raise_to")
    max_raise_to = legal_actions.get("max_raise_to")
    if (
        "raise" in action_names
        and type(min_raise_to) is int
        and type(max_raise_to) is int
    ):
        parts.append(f"min raise-to {min_raise_to}")
        parts.append(f"max raise-to {max_raise_to}")
    elif "all_in" in action_names and type(max_raise_to) is int:
        parts.append(f"all-in target {max_raise_to}")
    return "; ".join(parts)


def _render_current_state(packet: Mapping[str, Any]) -> list[str]:
    state = packet.get("public_state")
    if not isinstance(state, Mapping):
        return []
    schema_version = state.get("schema_version")
    if schema_version not in (None, SCHEMA_VERSION):
        return [f"[Unsupported public state schema version: {schema_version}]"]
    if not any(
        field in state
        for field in (
            "hand_count",
            "round",
            "community_cards",
            "pot_total",
            "players",
            "current_player_name",
        )
    ):
        return []

    legal_line = _render_legal_actions(packet.get("legal_actions"))
    hand_count = state.get("hand_count", "?")
    round_name = STREET_LABELS.get(
        str(state.get("round", "")), str(state.get("round", "unknown")).title()
    )
    lines = [f"Current hand: {hand_count} — {round_name}"]
    board = state.get("community_cards", [])
    if isinstance(board, Sequence) and not isinstance(board, (str, bytes)):
        lines.append("Board: " + (" ".join(str(card) for card in board) or "—"))

    players = state.get("players", [])
    if isinstance(players, Sequence) and not isinstance(players, (str, bytes)):
        visible_players = [
            player
            for player in players
            if isinstance(player, Mapping) and "hole_cards" in player
        ]
        viewer_name = state.get("viewer_name", "You")
        viewer = next(
            (
                player for player in visible_players
                if player.get("name") == viewer_name
            ),
            visible_players[0] if len(visible_players) == 1 else None,
        )
        if viewer is not None:
            lines.append(
                "Your cards: "
                + " ".join(str(card) for card in viewer["hole_cards"])
            )
        lines.append(f"Pot: {state.get('pot_total', 0)}")
        stacks = " | ".join(
            f"{player.get('name')} {player.get('chips')}"
            for player in players
            if isinstance(player, Mapping)
            and "name" in player
            and "chips" in player
        )
        lines.append(f"Current stacks: {stacks}")
    current_player = state.get("current_player_name")
    if current_player is not None:
        lines.append(f"To act: {current_player}")
    if legal_line is not None:
        lines.append(legal_line)
    return lines


def render_session_result(result: Any) -> str:
    """Render one detached public packet without consulting or mutating game state."""
    packet = _packet_dict(result)
    events = packet.get("actions_since_cursor", ())
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise SessionRenderError("actions_since_cursor must be a sequence")
    cursor = packet.get("cursor", 0)
    _validate_event_slice(events, cursor)

    lines = []
    show_end_stacks = _show_end_stacks(packet)
    next_hand_started = packet.get("next_hand_started") is True
    state = packet.get("public_state")
    current_hand_count = (
        state.get("hand_count") if isinstance(state, Mapping) else None
    )
    new_hand_marker_rendered = False
    for event in events:
        if (
            next_hand_started
            and not new_hand_marker_rendered
            and event.get("hand_count") == current_hand_count
        ):
            lines.append(f"New hand started: Hand {current_hand_count}")
            new_hand_marker_rendered = True
        lines.extend(_render_event(event, show_end_stacks=show_end_stacks))

    error = packet.get("error")
    if packet.get("ok") is False and isinstance(error, Mapping):
        lines.extend(_render_current_state(packet))
        retryable = "yes" if error.get("retryable") is True else "no"
        lines.append(
            f"Error {error.get('code', 'UNKNOWN')}: "
            f"{error.get('message', 'session request failed')} "
            f"(retryable: {retryable})"
        )
        return "\n".join(lines)

    if next_hand_started and not new_hand_marker_rendered:
        hand_count = current_hand_count if current_hand_count is not None else "?"
        lines.append(f"New hand started: Hand {hand_count}")
    lines.extend(_render_current_state(packet))
    return "\n".join(lines)
