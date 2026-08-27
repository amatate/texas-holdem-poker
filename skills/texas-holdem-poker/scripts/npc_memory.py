"""Aggregate-only NPC adaptation derived from validated public poker events."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import math


MAX_RELATIVE_SHIFT = 0.15
MEMORY_SCHEMA_VERSION = 1
_NEGLIGIBLE_ADJUSTMENT = 1e-6

ADJUSTABLE_PARAMETERS = frozenset({
    "preflop_initiative",
    "preflop_reraise",
    "preflop_calling",
    "position_sensitivity",
    "postflop_initiative",
    "delayed_action",
    "weak_hand_pressure",
    "draw_aggression",
    "pressure_resistance",
    "stack_pressure",
    "adaptation_rate",
    "volatility",
})

_AGGRESSIVE_ACTIONS = frozenset({
    "raise", "all_in_raise", "all_in_raise_short",
})
_ACTION_VALUES = frozenset({
    "fold", "check", "call", "raise", "all_in_call",
    "all_in_raise", "all_in_raise_short",
})
_ACTION_STREETS = frozenset({"preflop", "flop", "turn", "river"})
_DEALT_STREETS = frozenset({"flop", "turn", "river"})
_HAND_RANK_NAMES = frozenset({
    "High Card", "One Pair", "Two Pair", "Three of a Kind", "Straight",
    "Flush", "Full House", "Four of a Kind", "Straight Flush",
})


class MemoryValidationError(ValueError):
    """Raised when persisted memory or memory input crosses its public boundary."""


def _finite_nonnegative(value, field_name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise MemoryValidationError(f"{field_name} must be a finite non-negative number")
    return value


@dataclass
class OpponentStats:
    preflop_raise_opportunities: float = 0.0
    preflop_raises: float = 0.0
    fold_to_bet_opportunities: float = 0.0
    folds_to_bet: float = 0.0
    aggressive_actions: float = 0.0
    aggressive_amount_total: float = 0.0
    revealed_showdowns: float = 0.0
    strong_showdowns: float = 0.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict:
            raise MemoryValidationError("opponent stats must be a JSON object")
        expected = {definition.name for definition in cls.__dataclass_fields__.values()}
        unexpected = set(data) - expected
        if unexpected:
            raise MemoryValidationError(
                f"opponent stats contain unsupported fields: {sorted(unexpected)}"
            )
        values = {
            key: _finite_nonnegative(data.get(key, 0.0), f"opponent stat {key}")
            for key in expected
        }
        if values["preflop_raises"] > values["preflop_raise_opportunities"]:
            raise MemoryValidationError("preflop raises exceed their opportunities")
        if values["folds_to_bet"] > values["fold_to_bet_opportunities"]:
            raise MemoryValidationError("folds to bet exceed their opportunities")
        if values["strong_showdowns"] > values["revealed_showdowns"]:
            raise MemoryValidationError("strong showdowns exceed revealed showdowns")
        return cls(**values)


@dataclass
class NPCMemory:
    players: dict[str, OpponentStats] = field(default_factory=dict)
    adjustments: dict[str, float] = field(default_factory=dict)
    last_processed_hand: int = 0
    schema_version: int = MEMORY_SCHEMA_VERSION

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "players": {
                name: stats.to_dict() for name, stats in self.players.items()
            },
            "adjustments": dict(self.adjustments),
            "last_processed_hand": self.last_processed_hand,
        }

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return cls.from_dict(data.to_dict())
        if type(data) is not dict:
            raise MemoryValidationError("NPC memory must be a JSON object")
        if not data:
            return cls()
        allowed = {
            "schema_version", "players", "adjustments", "last_processed_hand",
        }
        unexpected = set(data) - allowed
        if unexpected:
            raise MemoryValidationError(
                f"NPC memory contains unsupported fields: {sorted(unexpected)}"
            )
        schema_version = data.get("schema_version", MEMORY_SCHEMA_VERSION)
        if type(schema_version) is not int or schema_version != MEMORY_SCHEMA_VERSION:
            raise MemoryValidationError("NPC memory schema version is unsupported")
        raw_players = data.get("players", {})
        if type(raw_players) is not dict:
            raise MemoryValidationError("NPC memory players must be a JSON object")
        players = {}
        for name, raw_stats in raw_players.items():
            if type(name) is not str or not name:
                raise MemoryValidationError("NPC memory opponent names must be non-empty strings")
            players[name] = OpponentStats.from_dict(raw_stats)
        raw_adjustments = data.get("adjustments", {})
        if type(raw_adjustments) is not dict:
            raise MemoryValidationError("NPC memory adjustments must be a JSON object")
        adjustments = {}
        for key, value in raw_adjustments.items():
            if key not in ADJUSTABLE_PARAMETERS:
                raise MemoryValidationError(f"unsupported NPC adjustment: {key}")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise MemoryValidationError(f"NPC adjustment {key} must be finite")
            adjustments[key] = float(value)
        last_processed_hand = data.get("last_processed_hand", 0)
        if type(last_processed_hand) is not int or last_processed_hand < 0:
            raise MemoryValidationError("last_processed_hand must be a non-negative integer")
        return cls(
            players=players,
            adjustments=adjustments,
            last_processed_hand=last_processed_hand,
            schema_version=schema_version,
        )


def _validated_public_events(events):
    if type(events) not in (list, tuple):
        raise MemoryValidationError("memory input must be a list of public events")

    # This local import keeps npc_memory independent at module-import time while
    # using the engine's single authoritative public-event contract.
    from poker_engine import (
        CANONICAL_CARDS,
        EVENT_CHIP_FIELDS,
        PUBLIC_EVENT_FIELDS,
        REQUIRED_EVENT_FIELDS,
    )

    validated = []
    base_fields = {"event_id", "type", "hand_count"}
    for raw_event in events:
        if not isinstance(raw_event, Mapping):
            raise MemoryValidationError("each public event must be a JSON object")
        event = dict(raw_event)
        event_type = event.get("type")
        if type(event_type) is not str or event_type not in PUBLIC_EVENT_FIELDS:
            raise MemoryValidationError("memory input contains an unsupported public event")
        allowed = base_fields | PUBLIC_EVENT_FIELDS[event_type]
        unexpected = set(event) - allowed
        if unexpected:
            raise MemoryValidationError(
                f"memory input contains private or unsupported fields: {sorted(unexpected)}"
            )
        required = base_fields | REQUIRED_EVENT_FIELDS[event_type]
        missing = required - set(event)
        if missing:
            raise MemoryValidationError(
                f"public event is missing required fields: {sorted(missing)}"
            )
        for integer_field in {"event_id", "hand_count"} | EVENT_CHIP_FIELDS[event_type]:
            if type(event[integer_field]) is not int:
                raise MemoryValidationError(
                    f"public event {integer_field} must be an integer"
                )
            if event[integer_field] < 0 or (
                integer_field == "event_id" and event[integer_field] == 0
            ):
                raise MemoryValidationError(
                    f"public event {integer_field} must be non-negative"
                )
        if "player" in required and (
            type(event["player"]) is not str or not event["player"]
        ):
            raise MemoryValidationError("public event player must be a non-empty string")
        next_player = event.get("next_player")
        if "next_player" in required and not (
            next_player is None or (type(next_player) is str and next_player)
        ):
            raise MemoryValidationError(
                "public event next_player must be null or a non-empty string"
            )

        if event_type == "action":
            if (
                type(event["street"]) is not str
                or event["street"] not in _ACTION_STREETS
            ):
                raise MemoryValidationError("public action event has an invalid street")
            if (
                type(event["action"]) is not str
                or event["action"] not in _ACTION_VALUES
            ):
                raise MemoryValidationError("public action event has an invalid action")
        elif event_type == "street":
            if (
                type(event["street"]) is not str
                or event["street"] not in _DEALT_STREETS
            ):
                raise MemoryValidationError("public street event has an invalid street")
            cards = event["community_cards"]
            if type(cards) is not list or any(
                type(card) is not str or card not in CANONICAL_CARDS for card in cards
            ):
                raise MemoryValidationError(
                    "public street community_cards must be a list of card codes"
                )
        elif event_type == "showdown_player":
            if (
                type(event["hand_rank_name"]) is not str
                or event["hand_rank_name"] not in _HAND_RANK_NAMES
            ):
                raise MemoryValidationError("public showdown has an invalid hand rank")
            if type(event["score_repr"]) is not str or not event["score_repr"]:
                raise MemoryValidationError("public showdown score_repr must be a string")
        elif event_type == "hand_finished":
            winners = event["winners"]
            if type(winners) is not list or any(
                type(winner) is not str or not winner for winner in winners
            ):
                raise MemoryValidationError(
                    "public hand_finished winners must be a list of player names"
                )
        elif event_type == "tournament_finished":
            winner = event["winner"]
            if not (winner is None or (type(winner) is str and winner)):
                raise MemoryValidationError(
                    "public tournament winner must be null or a player name"
                )
        validated.append(event)
    return validated


def _smoothed_rate(successes, opportunities, *, prior_rate, prior_weight=4.0):
    return (successes + prior_rate * prior_weight) / (opportunities + prior_weight)


def _derive_adjustments(players, previous):
    adjustments = dict(previous)
    if not players:
        return adjustments
    preflop_opportunities = sum(
        stats.preflop_raise_opportunities for stats in players.values()
    )
    preflop_raises = sum(stats.preflop_raises for stats in players.values())
    fold_opportunities = sum(
        stats.fold_to_bet_opportunities for stats in players.values()
    )
    folds = sum(stats.folds_to_bet for stats in players.values())
    aggressive_actions = sum(stats.aggressive_actions for stats in players.values())
    aggressive_amount_total = sum(
        stats.aggressive_amount_total for stats in players.values()
    )
    revealed_showdowns = sum(
        stats.revealed_showdowns for stats in players.values()
    )
    strong_showdowns = sum(stats.strong_showdowns for stats in players.values())

    pressure_signals = []
    weak_pressure_signals = []

    if preflop_opportunities:
        raise_rate = _smoothed_rate(
            preflop_raises, preflop_opportunities, prior_rate=.25
        )
        aggression_signal = (raise_rate - .25) * .25
        pressure_signals.append(aggression_signal)
        adjustments["preflop_reraise"] = aggression_signal
    if fold_opportunities:
        fold_rate = _smoothed_rate(folds, fold_opportunities, prior_rate=.35)
        fold_signal = (fold_rate - .35) * .40
        weak_pressure_signals.append(fold_signal)
        adjustments["postflop_initiative"] = fold_signal * .50
    if aggressive_actions:
        # Convert mean chips added into a saturating 0..1 intensity before
        # smoothing it by the decaying number of observations. A single huge
        # amount can approach, but never exceed, the bounded signal ceiling.
        mean_amount = aggressive_amount_total / aggressive_actions
        observed_intensity = mean_amount / (mean_amount + 100.0)
        smoothed_intensity = (
            observed_intensity * aggressive_actions + .25 * 4.0
        ) / (aggressive_actions + 4.0)
        pressure_signals.append((smoothed_intensity - .25) * .20)
    if revealed_showdowns:
        strong_rate = _smoothed_rate(
            strong_showdowns, revealed_showdowns, prior_rate=.50
        )
        weak_pressure_signals.append((.50 - strong_rate) * .20)

    if pressure_signals:
        adjustments["pressure_resistance"] = max(
            -.30, min(.30, sum(pressure_signals))
        )
    if weak_pressure_signals:
        adjustments["weak_hand_pressure"] = max(
            -.30, min(.30, sum(weak_pressure_signals))
        )
    return adjustments


def update_memory(memory, events, observer=None):
    """Return memory updated only from a validated public event sequence."""
    result = NPCMemory.from_dict(memory)
    public_events = _validated_public_events(events)
    if observer is not None and (type(observer) is not str or not observer):
        raise MemoryValidationError("observer must be a non-empty player name")

    latest_aggressor_by_street = {}
    for event in public_events:
        event_type = event["type"]
        player_name = event.get("player")
        if event_type == "action":
            action = event["action"]
            street = event["street"]
            faced_bet = (
                street in latest_aggressor_by_street
                and latest_aggressor_by_street[street] != player_name
            )
            if player_name != observer:
                stats = result.players.setdefault(player_name, OpponentStats())
                if street == "preflop":
                    stats.preflop_raise_opportunities += 1
                    if action in _AGGRESSIVE_ACTIONS:
                        stats.preflop_raises += 1
                if faced_bet:
                    stats.fold_to_bet_opportunities += 1
                    if action == "fold":
                        stats.folds_to_bet += 1
                if action in _AGGRESSIVE_ACTIONS:
                    stats.aggressive_actions += 1
                    stats.aggressive_amount_total += event["amount_added"]
            if action in _AGGRESSIVE_ACTIONS:
                latest_aggressor_by_street[street] = player_name
        elif event_type == "showdown_player" and player_name != observer:
            stats = result.players.setdefault(player_name, OpponentStats())
            stats.revealed_showdowns += 1
            if event["hand_rank_name"] not in {"High Card", "One Pair"}:
                stats.strong_showdowns += 1

    result.adjustments = _derive_adjustments(result.players, result.adjustments)
    return result


def effective_parameter(base, key, memory, adaptation_rate):
    """Apply one bounded memory shift without mutating the base profile."""
    if key not in ADJUSTABLE_PARAMETERS:
        raise MemoryValidationError(f"unsupported NPC parameter: {key}")
    if type(base) not in (int, float) or not math.isfinite(base) or not 0 <= base <= 1:
        raise MemoryValidationError("base NPC parameter must be normalized")
    if (
        type(adaptation_rate) not in (int, float)
        or not math.isfinite(adaptation_rate)
        or not 0 <= adaptation_rate <= 1
    ):
        raise MemoryValidationError("adaptation_rate must be normalized")
    typed_memory = NPCMemory.from_dict(memory)
    requested = typed_memory.adjustments.get(key, 0.0) * adaptation_rate
    limit = abs(base) * MAX_RELATIVE_SHIFT
    bounded_shift = max(-limit, min(limit, requested))
    return max(0.0, min(1.0, base + bounded_shift))


def decay_memory(memory, factor=.90):
    """Return a copy with short-term evidence and adjustments decayed."""
    if type(factor) not in (int, float) or not math.isfinite(factor) or not 0 <= factor <= 1:
        raise MemoryValidationError("memory decay factor must be between zero and one")
    typed_memory = NPCMemory.from_dict(memory)
    adjustments = {
        key: value * factor
        for key, value in typed_memory.adjustments.items()
        if abs(value * factor) >= _NEGLIGIBLE_ADJUSTMENT
    }
    players = {
        name: OpponentStats.from_dict({
            key: value * factor for key, value in stats.to_dict().items()
        })
        for name, stats in typed_memory.players.items()
    }
    return replace(typed_memory, players=players, adjustments=adjustments)
