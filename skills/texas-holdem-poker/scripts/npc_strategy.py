"""Privacy-bounded inputs and derived context for NPC poker decisions.

This module deliberately contains no engine-state parameter.  Later strategy
code may receive an ``NPCObservation`` only, which makes hidden cards, deck
order, and other NPC private records unavailable by construction.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass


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
