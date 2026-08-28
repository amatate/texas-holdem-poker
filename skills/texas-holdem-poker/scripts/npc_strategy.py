"""Privacy-bounded inputs and derived context for NPC poker decisions.

This module deliberately contains no engine-state parameter.  Later strategy
code may receive an ``NPCObservation`` only, which makes hidden cards, deck
order, and other NPC private records unavailable by construction.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass
import math

from npc_memory import NPCMemory, effective_parameter


class FrozenMapping(Mapping):
    """A recursively immutable mapping used inside strategy observations."""

    __slots__ = ("_values",)

    def __init__(self, values):
        self._values = {key: _freeze(value) for key, value in values.items()}

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

    def __repr__(self):
        return f"FrozenMapping({self._values!r})"


def _freeze(value):
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return copy.deepcopy(value)


def _plain_copy(value):
    if isinstance(value, Mapping):
        return {key: _plain_copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_copy(item) for item in value]
    return copy.deepcopy(value)


@dataclass(frozen=True)
class LegalActions:
    actions: tuple[str, ...]
    to_call: int
    min_raise_to: int | None
    max_raise_to: int
    pot_total: int

    def __post_init__(self):
        object.__setattr__(self, "actions", tuple(self.actions))

    def to_dict(self):
        return {
            "actions": list(self.actions),
            "to_call": self.to_call,
            "min_raise_to": self.min_raise_to,
            "max_raise_to": self.max_raise_to,
            "pot_total": self.pot_total,
        }


@dataclass(frozen=True)
class NPCObservation:
    actor: str
    hole_cards: tuple[str, str]
    community_cards: tuple[str, ...]
    street: str
    position: str
    public_players: tuple[dict, ...]
    public_events: tuple[dict, ...]
    stack: int
    effective_stack: int
    big_blind: int
    hand_strength: float
    draw_strength: float
    had_initiative: bool
    prior_raise_count: int
    legal: LegalActions

    def __post_init__(self):
        object.__setattr__(self, "hole_cards", tuple(self.hole_cards))
        object.__setattr__(self, "community_cards", tuple(self.community_cards))
        object.__setattr__(
            self, "public_players", tuple(_freeze(row) for row in self.public_players)
        )
        object.__setattr__(
            self, "public_events", tuple(_freeze(event) for event in self.public_events)
        )

    def to_dict(self):
        return {
            "actor": self.actor,
            "hole_cards": list(self.hole_cards),
            "community_cards": list(self.community_cards),
            "street": self.street,
            "position": self.position,
            "public_players": _plain_copy(self.public_players),
            "public_events": _plain_copy(self.public_events),
            "stack": self.stack,
            "effective_stack": self.effective_stack,
            "big_blind": self.big_blind,
            "hand_strength": self.hand_strength,
            "draw_strength": self.draw_strength,
            "had_initiative": self.had_initiative,
            "prior_raise_count": self.prior_raise_count,
            "legal": self.legal.to_dict(),
        }


@dataclass(frozen=True)
class StrategyContext:
    position_score: float
    pot_odds: float
    effective_stack_bb: float
    hand_strength: float
    draw_strength: float
    hand_group: str

    def to_dict(self):
        return {
            "position_score": self.position_score,
            "pot_odds": self.pot_odds,
            "effective_stack_bb": self.effective_stack_bb,
            "hand_strength": self.hand_strength,
            "draw_strength": self.draw_strength,
            "hand_group": self.hand_group,
        }


_POSITION_SCORES = {
    "small_blind": 0.0,
    "big_blind": 0.1,
    "utg": 0.2,
    "middle": 0.45,
    "cutoff": 0.75,
    "button": 1.0,
}


def build_context(observation):
    """Return stable, public-only features for a strategy decision."""
    price = observation.legal.pot_total + observation.legal.to_call
    hand_group = (
        "strong" if observation.hand_strength >= 0.70
        else "marginal" if observation.hand_strength >= 0.38
        else "weak"
    )
    return StrategyContext(
        position_score=_POSITION_SCORES.get(observation.position, 0.45),
        pot_odds=(observation.legal.to_call / price) if price > 0 else 0.0,
        effective_stack_bb=(
            observation.effective_stack / observation.big_blind
            if observation.big_blind > 0 else 0.0
        ),
        hand_strength=observation.hand_strength,
        draw_strength=observation.draw_strength,
        hand_group=hand_group,
    )


@dataclass(frozen=True)
class NPCDecision:
    action: str
    amount: int | None
    private_trace: dict

    def __post_init__(self):
        object.__setattr__(self, "private_trace", copy.deepcopy(self.private_trace))


_ACTION_ORDER = ("fold", "check", "call", "raise", "all_in")
_POSTFLOP_SIZE_BUCKETS = (0.35, 0.70, 1.10)
_PREFLOP_SIZE_MULTIPLES = (2.5, 3.5, 5.0)
_PREFLOP_RERAISE_POT_MULTIPLES = (0.60, 0.90, 1.20)
_PUBLIC_AGGRESSIVE_ACTIONS = frozenset({
    "raise", "all_in_raise", "all_in_raise_short",
})


@dataclass(frozen=True)
class _RaiseSizing:
    bucket: float
    draw: float
    unclamped_target: int
    final_target: int

    def to_trace(self, conversion):
        return {
            "bucket": self.bucket,
            "draw": self.draw,
            "unclamped_target": self.unclamped_target,
            "final_target": self.final_target,
            "conversion": conversion,
        }


def _ordered_legal_actions(observation):
    legal = set(observation.legal.actions)
    if observation.legal.to_call == 0 and "check" in legal:
        legal.discard("fold")
    return tuple(action for action in _ACTION_ORDER if action in legal)


def _relevant_opponent(observation):
    """Select the current street's latest pressurer, then nearest public actor."""
    current_actions = [
        event for event in observation.public_events
        if event.get("type") == "action"
        and event.get("street") == observation.street
    ]
    for event in reversed(current_actions):
        if event.get("action") in _PUBLIC_AGGRESSIVE_ACTIONS:
            if event.get("player") != observation.actor:
                return event.get("player")
            break
    for event in reversed(current_actions):
        if event.get("player") != observation.actor:
            return event.get("player")
    live_opponents = [
        player.get("name") for player in observation.public_players
        if player.get("name") != observation.actor
        and not player.get("folded", False)
        and not player.get("eliminated", False)
    ]
    return live_opponents[0] if len(live_opponents) == 1 else None


def action_weights(observation, profile, memory):
    """Return mixed-strategy weights for exactly the engine-legal actions."""
    typed_memory = NPCMemory.from_dict(memory)
    relevant_opponent = _relevant_opponent(observation)
    effective = {
        key: effective_parameter(
            getattr(profile, key), key, typed_memory, profile.adaptation_rate,
            opponent_name=relevant_opponent,
        )
        for key in (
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
        )
    }
    context = build_context(observation)
    actions = _ordered_legal_actions(observation)
    weights = {action: 0.03 for action in actions}
    if not weights:
        return weights

    passive = "call" if "call" in weights else "check" if "check" in weights else None
    aggressive = "raise" if "raise" in weights else "all_in" if "all_in" in weights else None
    short_stack = max(0.0, 1.0 - min(context.effective_stack_bb / 40.0, 1.0))

    if observation.street == "preflop":
        if observation.prior_raise_count:
            if aggressive:
                weights[aggressive] += effective["preflop_reraise"] * (
                    0.15 + 0.85 * context.hand_strength
                ) * (0.75 + 0.50 * effective["pressure_resistance"])
            if passive:
                weights[passive] += effective["preflop_calling"] * (
                    0.20 + 0.80 * context.hand_strength
                ) * (0.75 + 0.50 * effective["pressure_resistance"])
        else:
            position_bonus = (
                context.position_score * effective["position_sensitivity"] * 0.55
            )
            if aggressive:
                weights[aggressive] += effective["preflop_initiative"] * (
                    0.10 + 0.90 * context.hand_strength + position_bonus
                )
            if passive:
                weights[passive] += effective["preflop_calling"] * (
                    0.25 + 0.65 * context.hand_strength
                )
    else:
        if aggressive:
            value_pressure = context.hand_strength * effective["postflop_initiative"]
            draw_pressure = context.draw_strength * effective["draw_aggression"]
            weak_pressure = (
                (1.0 - context.hand_strength)
                * effective["weak_hand_pressure"]
                * 0.45
            )
            initiative_pressure = (
                effective["postflop_initiative"] * 0.25
                if observation.had_initiative else 0.0
            )
            weights[aggressive] += (
                value_pressure + draw_pressure + weak_pressure + initiative_pressure
            )
        if passive:
            slow_play = (
                context.hand_strength * effective["delayed_action"]
                + context.draw_strength * (1.0 - effective["draw_aggression"]) * 0.35
            )
            resistance = (
                effective["pressure_resistance"]
                * (context.hand_strength + context.draw_strength * 0.45)
                if observation.legal.to_call else 0.20
            )
            weights[passive] += slow_play + resistance

    if aggressive:
        weights[aggressive] += short_stack * effective["stack_pressure"] * (
            0.15 + context.hand_strength * 0.35
        )
    if "fold" in weights:
        price_pressure = max(0.0, context.pot_odds - context.hand_strength)
        weak_fold = (1.0 - context.hand_strength) * (
            0.40 if observation.legal.to_call else 0.05
        )
        weights["fold"] += price_pressure + weak_fold
    return weights


def normalize_weights(weights):
    positive = {
        action: max(0.0, float(weight))
        for action, weight in weights.items()
        if math.isfinite(float(weight))
    }
    total = sum(positive.values())
    if total <= 0.0:
        raise ValueError("strategy produced no legal action weight")
    return {action: weight / total for action, weight in positive.items()}


def sample_weighted(weights, rng):
    draw = rng.random()
    cumulative = 0.0
    for action, probability in weights.items():
        cumulative += probability
        if probability > 0.0 and draw <= cumulative:
            return action, draw
    return next(reversed(weights)), draw


def _sample_raise_sizing(observation, profile, rng):
    legal = observation.legal
    if legal.min_raise_to is None:
        raise ValueError("raise sizing requires a legal raise target")
    if legal.min_raise_to > legal.max_raise_to:
        raise ValueError("raise bounds are invalid")

    if observation.street == "preflop":
        buckets = _PREFLOP_SIZE_MULTIPLES
        bucket, draw = sample_weighted(
            dict(zip(buckets, profile.size_preference)), rng
        )
        current_bet = max(0, legal.max_raise_to - observation.stack)
        call_target = current_bet + legal.to_call
        if observation.prior_raise_count:
            pressure_pot = legal.pot_total + legal.to_call
            reraise_multiple = dict(zip(
                _PREFLOP_SIZE_MULTIPLES,
                _PREFLOP_RERAISE_POT_MULTIPLES,
            ))[bucket]
            unclamped_target = call_target + round(
                pressure_pot * reraise_multiple
            )
        else:
            unclamped_target = round(observation.big_blind * bucket)
    else:
        buckets = _POSTFLOP_SIZE_BUCKETS
        bucket, draw = sample_weighted(
            dict(zip(buckets, profile.size_preference)), rng
        )
        increment = round(legal.pot_total * bucket)
        current_bet = max(0, legal.max_raise_to - observation.stack)
        call_target = current_bet + legal.to_call
        unclamped_target = call_target + increment
    final_target = max(
        legal.min_raise_to,
        min(unclamped_target, legal.max_raise_to),
    )
    return _RaiseSizing(bucket, draw, unclamped_target, final_target)


def sample_raise_to(observation, profile, rng):
    """Sample one legal raise-to total without exposing strategy internals."""
    return _sample_raise_sizing(observation, profile, rng).final_target


def choose_action(observation, profile, memory, rng):
    raw = action_weights(observation, profile, memory)
    effective_volatility = effective_parameter(
        profile.volatility,
        "volatility",
        memory,
        profile.adaptation_rate,
        opponent_name=_relevant_opponent(observation),
    )
    noisy = {
        action: weight * rng.uniform(
            1.0 - effective_volatility, 1.0 + effective_volatility
        )
        for action, weight in raw.items()
    }
    probabilities = normalize_weights(noisy)
    sampled_action, draw = sample_weighted(probabilities, rng)
    action = sampled_action
    amount = None
    trace = {
        "context": build_context(observation).to_dict(),
        "weights": probabilities,
        "draw": draw,
        "sampled_action": sampled_action,
    }
    if action == "raise":
        sizing = _sample_raise_sizing(observation, profile, rng)
        if (
            sizing.final_target == observation.legal.max_raise_to
            and "all_in" in observation.legal.actions
        ):
            action = "all_in"
            trace["sizing"] = sizing.to_trace("clamped_to_all_in")
        else:
            amount = sizing.final_target
            trace["sizing"] = sizing.to_trace("raise")
    trace["final_decision_action"] = action
    return NPCDecision(
        action,
        amount,
        trace,
    )
