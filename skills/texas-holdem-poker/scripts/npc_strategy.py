"""Privacy-bounded inputs and derived context for NPC poker decisions.

This module deliberately contains no engine-state parameter.  Later strategy
code may receive an ``NPCObservation`` only, which makes hidden cards, deck
order, and other NPC private records unavailable by construction.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LegalActions:
    actions: tuple[str, ...]
    to_call: int
    min_raise_to: int | None
    max_raise_to: int
    pot_total: int

    def to_dict(self):
        return asdict(self)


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

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class StrategyContext:
    position_score: float
    pot_odds: float
    effective_stack_bb: float
    hand_strength: float
    draw_strength: float
    hand_group: str

    def to_dict(self):
        return asdict(self)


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
