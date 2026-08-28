"""Deterministic mixed-strategy acceptance simulator.

The simulator deliberately constructs the same privacy-bounded observations and
calls the same profile/decision APIs used by live NPC play.  It does not inspect
or bypass engine internals.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import random

from npc_memory import NPCMemory
from npc_profiles import generate_profiles
from npc_strategy import LegalActions, NPCObservation, build_context, choose_action


PROFILE_IDS = ("profile_1", "profile_2", "profile_3", "profile_4")
PASSIVE_ACTIONS = frozenset({"check", "call"})
AGGRESSIVE_ACTIONS = frozenset({"raise", "all_in"})
FINAL_SIZE_CATEGORIES = ("small", "medium", "large", "all_in")
PREFLOP_FINAL_SIZE_BOUNDARIES = (3.0, 4.25)
POSTFLOP_FINAL_SIZE_BOUNDARIES = (0.525, 0.90)


@dataclass(frozen=True)
class Scenario:
    name: str
    street: str
    position: str
    hand_strength: float
    draw_strength: float
    had_initiative: bool
    prior_raise_count: int
    stack: int
    effective_stack: int
    legal: LegalActions

    def observation(self, actor):
        board = () if self.street == "preflop" else (
            ("2c", "7d", "Jh") if self.street == "flop" else
            ("2c", "7d", "Jh", "Ks") if self.street == "turn" else
            ("2c", "7d", "Jh", "Ks", "4c")
        )
        return NPCObservation(
            actor=actor,
            hole_cards=("Ah", "Qc"),
            community_cards=board,
            street=self.street,
            position=self.position,
            public_players=(),
            public_events=(),
            stack=self.stack,
            effective_stack=self.effective_stack,
            big_blind=10,
            hand_strength=self.hand_strength,
            draw_strength=self.draw_strength,
            had_initiative=self.had_initiative,
            prior_raise_count=self.prior_raise_count,
            legal=self.legal,
        )


def _legal(actions, *, to_call, min_raise_to, max_raise_to, pot_total):
    return LegalActions(
        actions=actions,
        to_call=to_call,
        min_raise_to=min_raise_to,
        max_raise_to=max_raise_to,
        pot_total=pot_total,
    )


def build_representative_scenarios():
    """Return the fixed matrix of distinct representative poker decisions."""
    preflop_open = _legal(
        ("fold", "call", "raise", "all_in"), to_call=10,
        min_raise_to=30, max_raise_to=500, pot_total=15,
    )
    free_postflop = _legal(
        ("check", "raise", "all_in"), to_call=0,
        min_raise_to=20, max_raise_to=500, pot_total=100,
    )
    return (
        Scenario("early_unopened_preflop", "preflop", "utg", .46, .05,
                 False, 0, 500, 500, preflop_open),
        Scenario("late_unopened_preflop", "preflop", "button", .42, .05,
                 False, 0, 500, 500, preflop_open),
        Scenario(
            "facing_preflop_raise", "preflop", "cutoff", .55, .08,
            False, 1, 500, 500,
            _legal(("fold", "call", "raise", "all_in"), to_call=30,
                   min_raise_to=90, max_raise_to=500, pot_total=75),
        ),
        Scenario("strong_postflop", "flop", "middle", .82, .08,
                 False, 0, 500, 500, free_postflop),
        Scenario("marginal_made_hand", "turn", "cutoff", .52, .10,
                 False, 0, 500, 500, free_postflop),
        Scenario("weak_with_initiative", "flop", "button", .24, .05,
                 True, 0, 500, 500, free_postflop),
        Scenario("weak_without_initiative", "flop", "big_blind", .24, .05,
                 False, 0, 500, 500, free_postflop),
        Scenario("live_draw", "turn", "cutoff", .32, .65,
                 False, 0, 500, 500, free_postflop),
        Scenario(
            "shallow_stack", "flop", "small_blind", .48, .22,
            False, 0, 80, 80,
            _legal(("fold", "call", "raise", "all_in"), to_call=20,
                   min_raise_to=60, max_raise_to=80, pot_total=80),
        ),
        Scenario(
            "facing_small_bet", "flop", "button", .48, .18,
            False, 0, 400, 400,
            _legal(("fold", "call", "raise", "all_in"), to_call=15,
                   min_raise_to=50, max_raise_to=400, pot_total=120),
        ),
        Scenario(
            "facing_large_bet", "river", "middle", .48, 0.0,
            False, 0, 400, 400,
            _legal(("fold", "call", "raise", "all_in"), to_call=100,
                   min_raise_to=300, max_raise_to=400, pot_total=100),
        ),
    )


def _seeded_rng(seed, scenario_name, profile_id):
    material = f"{seed}|{scenario_name}|{profile_id}".encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived)


def _is_legal(decision, observation):
    if decision.action not in observation.legal.actions:
        return False
    if decision.action != "raise":
        return decision.amount is None
    return (
        decision.amount is not None
        and observation.legal.min_raise_to is not None
        and observation.legal.min_raise_to <= decision.amount
        <= observation.legal.max_raise_to
    )


def final_sizing_category(decision, observation):
    """Classify the final player-visible aggressive action.

    Ordinary raises use their final legal raise increment: big-blind multiples
    preflop and pot fractions postflop.  Both direct and converted all-ins are
    reported in their own category.  Sampled hidden sizing data is deliberately
    irrelevant to this classification.
    """
    if decision.action == "all_in":
        return "all_in"
    if decision.action != "raise":
        return None
    if decision.amount is None:
        raise ValueError("a final raise requires a target amount")

    current_bet = max(0, observation.legal.max_raise_to - observation.stack)
    call_target = current_bet + observation.legal.to_call
    raise_increment = decision.amount - call_target
    if raise_increment <= 0:
        raise ValueError("a final raise must increase the call target")

    if observation.street == "preflop":
        if observation.big_blind <= 0:
            raise ValueError("preflop final sizing requires a positive big blind")
        ratio = raise_increment / observation.big_blind
        boundaries = PREFLOP_FINAL_SIZE_BOUNDARIES
    else:
        if observation.legal.pot_total <= 0:
            raise ValueError("postflop final sizing requires a positive pot")
        ratio = raise_increment / observation.legal.pot_total
        boundaries = POSTFLOP_FINAL_SIZE_BOUNDARIES

    if ratio < boundaries[0]:
        return "small"
    if ratio < boundaries[1]:
        return "medium"
    return "large"


def _frequencies(counts, denominator):
    return {
        key: (counts[key] / denominator if denominator else 0.0)
        for key in sorted(counts)
    }


def run_scenarios(decisions=10_000, seed=20260827):
    """Return a stable, JSON-safe report for exactly ``decisions`` choices."""
    if type(decisions) is not int or decisions <= 0:
        raise ValueError("decisions must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    scenarios = build_representative_scenarios()
    profiles = generate_profiles(PROFILE_IDS, seed=seed)
    strata = tuple(
        (scenario, profile_id)
        for scenario in scenarios
        for profile_id in PROFILE_IDS
    )
    base, remainder = divmod(decisions, len(strata))

    scenario_counts = {}
    profile_actions = {profile_id: Counter() for profile_id in PROFILE_IDS}
    profile_final_sizings = {
        profile_id: Counter({name: 0 for name in FINAL_SIZE_CATEGORIES})
        for profile_id in PROFILE_IDS
    }
    profile_totals = Counter()
    overlap_actions = {group: Counter() for group in ("strong", "marginal", "weak")}
    overlap_totals = Counter()
    strength_final_sizings = {
        group: Counter({name: 0 for name in FINAL_SIZE_CATEGORIES})
        for group in ("strong", "marginal", "weak")
    }
    unopened_actions = {profile_id: Counter() for profile_id in PROFILE_IDS}
    unopened_totals = Counter()
    strong_actions = Counter()
    draw_actions = Counter()
    illegal_action_count = 0

    for stratum_index, (scenario, profile_id) in enumerate(strata):
        count = base + (1 if stratum_index < remainder else 0)
        observation = scenario.observation(profile_id)
        profile = profiles[profile_id]
        rng = _seeded_rng(seed, scenario.name, profile_id)
        action_counts = Counter({action: 0 for action in observation.legal.actions})
        final_sizing_counts = Counter(
            {name: 0 for name in FINAL_SIZE_CATEGORIES}
        )
        strategy_context = build_context(observation)
        hand_group = strategy_context.hand_group

        for _ in range(count):
            decision = choose_action(observation, profile, NPCMemory(), rng)
            if not _is_legal(decision, observation):
                illegal_action_count += 1
            action_counts[decision.action] += 1
            profile_actions[profile_id][decision.action] += 1
            profile_totals[profile_id] += 1

            final_size = final_sizing_category(decision, observation)
            if final_size is not None:
                final_sizing_counts[final_size] += 1
                profile_final_sizings[profile_id][final_size] += 1
                if scenario.street != "preflop":
                    strength_final_sizings[hand_group][final_size] += 1

            if scenario.street != "preflop":
                overlap_actions[hand_group][decision.action] += 1
                overlap_totals[hand_group] += 1
            if scenario.name in {
                "early_unopened_preflop", "late_unopened_preflop",
            }:
                unopened_actions[profile_id][decision.action] += 1
                unopened_totals[profile_id] += 1
            if scenario.name == "strong_postflop":
                strong_actions[decision.action] += 1
            if scenario.name == "live_draw":
                draw_actions[decision.action] += 1

        final_sizing_total = sum(final_sizing_counts.values())
        profile_report = {
            "decision_count": count,
            "action_counts": dict(sorted(action_counts.items())),
            "action_frequencies": _frequencies(action_counts, count),
            "final_sizing_decision_count": final_sizing_total,
            "final_sizing_counts": dict(sorted(final_sizing_counts.items())),
            "final_sizing_frequencies": _frequencies(
                final_sizing_counts, final_sizing_total
            ),
        }
        scenario_report = scenario_counts.setdefault(
            scenario.name,
            {
                "decision_count": 0,
                "strength_group": hand_group,
                "context": {
                    "street": observation.street,
                    "position": observation.position,
                    "prior_raise_count": observation.prior_raise_count,
                    "had_initiative": observation.had_initiative,
                    "effective_stack_bb": strategy_context.effective_stack_bb,
                    "pot_odds": strategy_context.pot_odds,
                    "hand_strength": observation.hand_strength,
                    "draw_strength": observation.draw_strength,
                    "legal_actions": list(observation.legal.actions),
                },
                "profiles": {},
            },
        )
        scenario_report["decision_count"] += count
        scenario_report["profiles"][profile_id] = profile_report

    frequency_vectors = {}
    profile_final_sizing = {}
    for profile_id in PROFILE_IDS:
        total = profile_totals[profile_id]
        counts = profile_actions[profile_id]
        frequency_vectors[profile_id] = [
            sum(counts[action] for action in AGGRESSIVE_ACTIONS) / total,
            sum(counts[action] for action in PASSIVE_ACTIONS) / total,
            counts["fold"] / total,
        ]
        final_sizing_total = sum(profile_final_sizings[profile_id].values())
        profile_final_sizing[profile_id] = {
            "decision_count": final_sizing_total,
            "counts": dict(sorted(profile_final_sizings[profile_id].items())),
            "frequencies": _frequencies(
                profile_final_sizings[profile_id], final_sizing_total
            ),
        }

    strong_total = sum(strong_actions.values())
    draw_total = sum(draw_actions.values())
    return {
        "decision_count": decisions,
        "seed": seed,
        "illegal_action_count": illegal_action_count,
        "allocation": {
            "stratum_count": len(strata),
            "minimum_per_stratum": base,
            "maximum_per_stratum": base + (1 if remainder else 0),
        },
        "final_sizing_rules": {
            "all_in": {"category": "all_in"},
            "preflop": {
                "measure": "final_raise_increment_big_blinds",
                "small_upper_exclusive": PREFLOP_FINAL_SIZE_BOUNDARIES[0],
                "medium_upper_exclusive": PREFLOP_FINAL_SIZE_BOUNDARIES[1],
            },
            "postflop": {
                "measure": "final_raise_increment_pot_fraction",
                "small_upper_exclusive": POSTFLOP_FINAL_SIZE_BOUNDARIES[0],
                "medium_upper_exclusive": POSTFLOP_FINAL_SIZE_BOUNDARIES[1],
            },
        },
        "scenarios": scenario_counts,
        "unopened_preflop": {
            "raise_rate_by_profile": {
                profile_id: unopened_actions[profile_id]["raise"]
                / unopened_totals[profile_id]
                for profile_id in PROFILE_IDS
            },
        },
        "postflop_overlap": {
            group: _frequencies(overlap_actions[group], overlap_totals[group])
            for group in ("strong", "marginal", "weak")
        },
        "postflop_final_sizing_by_strength": {
            group: {
                "decision_count": sum(strength_final_sizings[group].values()),
                "counts": dict(sorted(strength_final_sizings[group].items())),
                "frequencies": _frequencies(
                    strength_final_sizings[group],
                    sum(strength_final_sizings[group].values()),
                ),
            }
            for group in ("strong", "marginal", "weak")
        },
        "strong_hand": {
            "passive_rate": sum(strong_actions[action] for action in PASSIVE_ACTIONS)
            / strong_total,
        },
        "draw": {
            "aggressive_rate": sum(draw_actions[action] for action in AGGRESSIVE_ACTIONS)
            / draw_total,
        },
        "frequency_vector_order": ["aggressive", "passive", "fold"],
        "frequency_vectors": frequency_vectors,
        "profile_final_sizing": profile_final_sizing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260827)
    args = parser.parse_args()
    print(json.dumps(run_scenarios(args.decisions, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
