# Poker NPC Hidden Strategy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every NPC a persistent hidden preference vector, reproducible mixed-strategy decisions, non-trivial bet sizing, and limited adaptation based only on public information.

**Architecture:** Separate identity from decisions. `npc_profiles.py` creates and serializes distinct persistent preference vectors; `npc_strategy.py` converts a privacy-filtered observation plus legal actions into weighted probabilities and one seeded action; `npc_memory.py` derives bounded, decaying adjustments exclusively from public events. The rules engine remains the authority that accepts or rejects the selected action.

**Tech Stack:** Python 3 standard library, dataclasses, `random.Random`, `unittest`, JSON.

**Spec:** `docs/superpowers/specs/2026-08-27-poker-skill-v2-design.md`

## Global Constraints

- Execute the rules-and-auditability plan first; this plan depends on `legal_actions`, schema v2 private state, event logs, and `npc_view`.
- Never pass the complete engine state to NPC strategy functions.
- Use one persisted random stream or persisted random state so the same state and seed replay the same decision sequence.
- Hidden preferences remain stable for the tournament; adaptation changes effective decision weights, not base profile values.
- Clamp every adaptive shift to ±15% of its base parameter and decay it after each hand.
- Keep decision traces private; no public event or player view may contain weights, draws, profile values, or memory.
- Use deterministic fixed-seed tests for exact behavior and distribution-range tests for long-run behavior.
- Run the full suite after each task: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`.

## File Map

- Create `skills/texas-holdem-poker/scripts/npc_profiles.py`: profile dataclass, seeded generation, distance constraint, JSON serialization.
- Create `skills/texas-holdem-poker/scripts/npc_strategy.py`: observation and decision types, feature extraction, mixed action weighting, sizing, deterministic sampling.
- Create `skills/texas-holdem-poker/scripts/npc_memory.py`: public-event aggregates, bounded adaptation, and decay.
- Create `skills/texas-holdem-poker/scripts/simulate_strategy.py`: fixed-scenario frequency report used by tests and tuning.
- Modify `skills/texas-holdem-poker/scripts/poker_engine.py`: assign profiles/memory to NPCs and persist the strategy RNG cursor/state.
- Modify `skills/texas-holdem-poker/scripts/state_views.py`: emit the exact `NPCObservation` input without hidden opponents' data.
- Create `skills/texas-holdem-poker/scripts/test_npc_profiles.py`: uniqueness, persistence, serialization, and parameter-bound tests.
- Create `skills/texas-holdem-poker/scripts/test_npc_strategy.py`: legality, reproducibility, overlap, position, initiative, and sizing tests.
- Create `skills/texas-holdem-poker/scripts/test_npc_memory.py`: public-only inputs, clamp, and decay tests.
- Create `skills/texas-holdem-poker/scripts/test_strategy_statistics.py`: 10,000-decision acceptance tests.

---

### Task 1: Define and persist distinct hidden NPC profiles

**Files:**
- Create: `skills/texas-holdem-poker/scripts/npc_profiles.py`
- Create: `skills/texas-holdem-poker/scripts/test_npc_profiles.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`

- [ ] **Step 1: Write failing profile generation and persistence tests**

```python
# test_npc_profiles.py
import unittest
from npc_profiles import NPCProfile, generate_profiles, profile_distance
from poker_engine import PokerEngine


class TestNPCProfiles(unittest.TestCase):
    def test_seeded_profiles_are_reproducible_and_distinct(self):
        first = generate_profiles(["Alice", "Bob", "Casey"], seed=101)
        second = generate_profiles(["Alice", "Bob", "Casey"], seed=101)
        self.assertEqual(first, second)
        pairs = [(a, b) for index, a in enumerate(first) for b in list(first)[index + 1:]]
        self.assertTrue(all(profile_distance(first[a], first[b]) >= 0.20 for a, b in pairs))

    def test_all_scalar_parameters_are_normalized(self):
        profiles = generate_profiles(["Alice", "Bob", "Casey"], seed=102)
        for profile in profiles.values():
            for value in profile.scalar_values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertAlmostEqual(sum(profile.size_preference), 1.0)

    def test_engine_persists_profiles_only_for_npcs(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=103)
        self.assertNotIn("profile", engine.player_by_name("You"))
        before = engine.player_by_name("Alice")["profile"]
        engine.start_next_hand()
        self.assertEqual(engine.player_by_name("Alice")["profile"], before)
```

- [ ] **Step 2: Run the focused test and confirm import/API failures**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_profiles.TestNPCProfiles`

Expected: import error for `npc_profiles`.

- [ ] **Step 3: Implement the profile type, seeded generator, and distance floor**

```python
# npc_profiles.py
from dataclasses import asdict, dataclass
import math
import random


@dataclass(frozen=True)
class NPCProfile:
    preflop_initiative: float
    preflop_reraise: float
    preflop_calling: float
    position_sensitivity: float
    postflop_initiative: float
    delayed_action: float
    weak_hand_pressure: float
    draw_aggression: float
    pressure_resistance: float
    size_preference: tuple[float, float, float]
    stack_pressure: float
    adaptation_rate: float
    volatility: float

    def to_dict(self):
        data = asdict(self)
        data["size_preference"] = list(self.size_preference)
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, "size_preference": tuple(data["size_preference"])})

    def scalar_values(self):
        data = self.to_dict()
        return [value for key, value in data.items() if key != "size_preference"]


def profile_distance(left, right):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left.scalar_values(), right.scalar_values())))
```

Define four internal centers such as initiative-heavy, pressure-resistant, deceptive-delayed, and volatile-balanced. For each NPC, select a center using the seeded RNG, add bounded jitter, normalize the sizing triple, and retry up to 100 times until the candidate is at least `0.20` from prior profiles; fail loudly if uniqueness cannot be satisfied. Persist `profile.to_dict()`, empty memory, and an empty private decision trace when initializing NPCs.

- [ ] **Step 4: Run profile and full regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_profiles`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/npc_profiles.py skills/texas-holdem-poker/scripts/test_npc_profiles.py skills/texas-holdem-poker/scripts/poker_engine.py
git commit -m "feat: add persistent hidden npc profiles"
```

### Task 2: Build a privacy-bounded observation and poker context

**Files:**
- Create: `skills/texas-holdem-poker/scripts/npc_strategy.py`
- Create: `skills/texas-holdem-poker/scripts/test_npc_strategy.py`
- Modify: `skills/texas-holdem-poker/scripts/state_views.py`

- [ ] **Step 1: Write failing observation privacy and feature tests**

```python
# test_npc_strategy.py
import json
import unittest
from npc_strategy import LegalActions, NPCObservation, build_context
from poker_engine import PokerEngine
from state_views import npc_observation


def make_observation(**overrides):
    legal_keys = {"actions", "to_call", "min_raise_to", "max_raise_to", "pot_total"}
    legal_values = {
        "actions": ("fold", "check", "raise", "all_in"),
        "to_call": 0,
        "min_raise_to": 40,
        "max_raise_to": 600,
        "pot_total": 60,
    }
    for key in legal_keys:
        if key in overrides:
            legal_values[key] = overrides.pop(key)
    values = {
        "actor": "Alice", "hole_cards": ("Ah", "7h"), "community_cards": (),
        "street": "preflop", "position": "cutoff", "public_players": (),
        "public_events": (), "stack": 600, "effective_stack": 600,
        "big_blind": 10, "hand_strength": .45, "draw_strength": .10,
        "had_initiative": False, "prior_raise_count": 0,
        "legal": LegalActions(**legal_values),
    }
    values.update(overrides)
    return NPCObservation(**values)


class TestNPCObservation(unittest.TestCase):
    def test_observation_contains_only_actor_hole_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=111)
        observation = npc_observation(engine.state, "Alice", engine.legal_actions("Alice"))
        payload = json.dumps(observation.to_dict())
        self.assertIn(str(engine.player_by_name("Alice")["hole_cards"][0]), payload)
        self.assertNotIn(str(engine.player_by_name("Bob")["hole_cards"][0]), payload)
        self.assertNotIn("deck", payload)

    def test_context_derives_position_stack_and_price(self):
        observation = make_observation(
            street="flop", position="button", pot_total=120, to_call=30,
            stack=600, effective_stack=450, hand_strength=0.55, draw_strength=0.40,
        )
        context = build_context(observation)
        self.assertEqual(context.position_score, 1.0)
        self.assertAlmostEqual(context.pot_odds, 30 / 150)
        self.assertAlmostEqual(context.effective_stack_bb, 45.0)
```

- [ ] **Step 2: Run focused tests and confirm missing strategy types**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestNPCObservation`

Expected: import error for `npc_strategy`.

- [ ] **Step 3: Implement immutable typed observations and context extraction**

```python
# npc_strategy.py
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LegalActions:
    actions: tuple[str, ...]
    to_call: int
    min_raise_to: int | None
    max_raise_to: int
    pot_total: int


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


def build_context(observation):
    position_scores = {
        "small_blind": 0.0, "big_blind": 0.1, "utg": 0.2,
        "middle": 0.45, "cutoff": 0.75, "button": 1.0,
    }
    price = observation.legal.pot_total + observation.legal.to_call
    hand_group = (
        "strong" if observation.hand_strength >= .70
        else "marginal" if observation.hand_strength >= .38
        else "weak"
    )
    return StrategyContext(
        position_score=position_scores[observation.position],
        pot_odds=observation.legal.to_call / price if price else 0.0,
        effective_stack_bb=observation.effective_stack / observation.big_blind,
        hand_strength=observation.hand_strength,
        draw_strength=observation.draw_strength,
        hand_group=hand_group,
    )
```

`npc_observation` must construct this type from the `npc_view` allow-list, calculate hand/draw strength from only the actor's cards plus community cards, and pass only events from the current hand. `build_context` maps positions to a stable `0.0..1.0` score, computes pot odds and stack-to-pot ratio with zero guards, and groups hand strength as weak/marginal/strong without exposing raw deck information.

- [ ] **Step 4: Run observation, privacy, and full tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestNPCObservation test_state_views`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/npc_strategy.py skills/texas-holdem-poker/scripts/test_npc_strategy.py skills/texas-holdem-poker/scripts/state_views.py
git commit -m "feat: build privacy-safe npc observations"
```

### Task 3: Implement mixed action weights and reproducible sampling

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/npc_strategy.py`
- Modify: `skills/texas-holdem-poker/scripts/test_npc_strategy.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`

- [ ] **Step 1: Add failing legality, overlap, position, and replay tests**

```python
# append to test_npc_strategy.py
from npc_profiles import NPCProfile
from npc_strategy import action_weights, choose_action
import random


def make_profile():
    return NPCProfile.from_dict({
            "preflop_initiative": .65, "preflop_reraise": .35, "preflop_calling": .45,
            "position_sensitivity": .70, "postflop_initiative": .60,
            "delayed_action": .30, "weak_hand_pressure": .22, "draw_aggression": .58,
            "pressure_resistance": .50, "size_preference": [.35, .45, .20],
            "stack_pressure": .40, "adaptation_rate": .10, "volatility": .25,
        })


class TestMixedStrategy(unittest.TestCase):
    def setUp(self):
        self.profile = make_profile()

    def test_decision_is_legal_and_seed_reproducible(self):
        observation = make_observation(actions=("fold", "call", "raise", "all_in"), to_call=20)
        left = choose_action(observation, self.profile, {}, random.Random(77))
        right = choose_action(observation, self.profile, {}, random.Random(77))
        self.assertEqual(left, right)
        self.assertIn(left.action, observation.legal.actions)

    def test_same_strength_has_action_probability_overlap(self):
        observation = make_observation(hand_strength=.45, draw_strength=.15)
        seen = {
            choose_action(observation, self.profile, {}, random.Random(seed)).action
            for seed in range(200)
        }
        self.assertGreaterEqual(len(seen), 2)

    def test_late_position_increases_unopened_preflop_raise_weight(self):
        early = make_observation(street="preflop", position="utg", prior_raise_count=0)
        late = make_observation(street="preflop", position="button", prior_raise_count=0)
        self.assertGreater(
            action_weights(late, self.profile, {})["raise"],
            action_weights(early, self.profile, {})["raise"],
        )
```

- [ ] **Step 2: Run focused tests and confirm absent decision logic**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestMixedStrategy`

Expected: import or attribute failures for `choose_action`.

- [ ] **Step 3: Implement bounded weight transforms and deterministic choice**

```python
# npc_strategy.py
@dataclass(frozen=True)
class NPCDecision:
    action: str
    amount: int | None
    private_trace: dict


def action_weights(observation, profile, memory):
    context = build_context(observation)
    weights = {action: 0.03 for action in observation.legal.actions}
    passive = "call" if "call" in weights else "check"
    aggressive = "raise" if "raise" in weights else "all_in"
    if observation.street == "preflop":
        if observation.prior_raise_count:
            weights[aggressive] += profile.preflop_reraise * context.hand_strength
            weights[passive] += profile.preflop_calling * context.hand_strength
        else:
            position_bonus = context.position_score * profile.position_sensitivity
            weights[aggressive] += profile.preflop_initiative * (context.hand_strength + position_bonus)
            weights[passive] += profile.preflop_calling * context.hand_strength
    else:
        value_pressure = context.hand_strength * profile.postflop_initiative
        draw_pressure = context.draw_strength * profile.draw_aggression
        weak_pressure = (1.0 - context.hand_strength) * profile.weak_hand_pressure
        weights[aggressive] += value_pressure + draw_pressure + weak_pressure
        weights[passive] += context.hand_strength * profile.delayed_action
    if "fold" in weights:
        weights["fold"] += max(0.0, context.pot_odds - context.hand_strength)
    return weights


def normalize_weights(weights):
    positive = {key: max(0.0, value) for key, value in weights.items()}
    total = sum(positive.values())
    if total == 0:
        raise ValueError("strategy produced no legal action weight")
    return {key: value / total for key, value in positive.items()}


def sample_weighted(weights, rng):
    draw = rng.random()
    cumulative = 0.0
    for action, probability in weights.items():
        cumulative += probability
        if draw <= cumulative:
            return action, draw
    return next(reversed(weights)), draw


def choose_action(observation, profile, memory, rng):
    raw = action_weights(observation, profile, memory)
    noisy = {
        action: weight * rng.uniform(1.0 - profile.volatility, 1.0 + profile.volatility)
        for action, weight in raw.items()
    }
    probabilities = normalize_weights(noisy)
    action, draw = sample_weighted(probabilities, rng)
    amount = observation.legal.min_raise_to if action == "raise" else None
    return NPCDecision(action, amount, {"weights": probabilities, "draw": draw})
```

Start each legal action at a small non-zero baseline except impossible dominated actions. Modify weights using hand/draw groups, unopened versus raised preflop state, position, initiative, stack pressure, the profile values, and bounded volatility noise. Strong postflop hands shift weight toward aggression but `delayed_action` preserves check/call probability; draws use `draw_aggression`; weak/marginal hands use `weak_hand_pressure` so they can bluff at controlled frequency. Filter illegal actions before normalization, then sample in stable action order.

Persist a strategy RNG counter in state. Recreate the per-decision RNG from `hashlib.sha256(f"{game_id}:{rng_seed}:{counter}".encode()).digest()` converted with `int.from_bytes`; do not use Python's process-randomized `hash()`. Add `try_npc_action(player, decision, expected_counter)` to apply the public action, append the private trace, and increment the counter inside one engine transaction; reject a stale counter without changing state. Store traces under that NPC's private `decision_traces`, capped at the latest 200 entries.

- [ ] **Step 4: Run strategy and replay regressions**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestMixedStrategy`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/npc_strategy.py skills/texas-holdem-poker/scripts/test_npc_strategy.py skills/texas-holdem-poker/scripts/poker_engine.py
git commit -m "feat: add reproducible mixed npc strategy"
```

### Task 4: Sample character-specific legal bet sizes

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/npc_strategy.py`
- Modify: `skills/texas-holdem-poker/scripts/test_npc_strategy.py`

- [ ] **Step 1: Add failing sizing boundary and distribution tests**

```python
# append to test_npc_strategy.py
from dataclasses import replace
from npc_strategy import sample_raise_to


class TestBetSizing(unittest.TestCase):
    def setUp(self):
        self.profile = make_profile()

    def test_raise_target_is_inside_engine_bounds(self):
        observation = make_observation(
            pot_total=200, min_raise_to=120, max_raise_to=700,
            actions=("fold", "call", "raise", "all_in"),
        )
        amount = sample_raise_to(observation, self.profile, random.Random(88))
        self.assertGreaterEqual(amount, 120)
        self.assertLessEqual(amount, 700)

    def test_large_size_profile_chooses_larger_average_target(self):
        small = replace(self.profile, size_preference=(.80, .15, .05))
        large = replace(self.profile, size_preference=(.05, .15, .80))
        observation = make_observation(pot_total=200, min_raise_to=100, max_raise_to=900)
        small_mean = sum(sample_raise_to(observation, small, random.Random(i)) for i in range(500)) / 500
        large_mean = sum(sample_raise_to(observation, large, random.Random(i)) for i in range(500)) / 500
        self.assertGreater(large_mean, small_mean + 80)
```

- [ ] **Step 2: Run sizing tests and confirm helper failures**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestBetSizing`

Expected: missing sizing helpers.

- [ ] **Step 3: Implement pot-relative size buckets with rule clamps**

```python
# npc_strategy.py
SIZE_BUCKETS = (0.35, 0.70, 1.10)

def sample_raise_to(observation, profile, rng):
    bucket, _ = sample_weighted(
        dict(zip(SIZE_BUCKETS, profile.size_preference)), rng
    )
    call_target = observation.legal.max_raise_to - observation.stack + observation.legal.to_call
    raw_target = call_target + round(observation.legal.pot_total * bucket)
    return max(
        observation.legal.min_raise_to,
        min(raw_target, observation.legal.max_raise_to),
    )
```

Use different modest bucket adjustments for preflop blind multiples and postflop pot fractions. If clamping reaches `max_raise_to`, return the dedicated `all_in` action instead of encoding an all-in as a normal raise. Put the raw bucket, unclamped target, and final target in the private trace.

- [ ] **Step 4: Run sizing and complete suite**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_strategy.TestBetSizing`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/npc_strategy.py skills/texas-holdem-poker/scripts/test_npc_strategy.py
git commit -m "feat: add npc-specific poker bet sizing"
```

### Task 5: Add public-only bounded adaptation and decay

**Files:**
- Create: `skills/texas-holdem-poker/scripts/npc_memory.py`
- Create: `skills/texas-holdem-poker/scripts/test_npc_memory.py`
- Modify: `skills/texas-holdem-poker/scripts/npc_strategy.py`
- Modify: `skills/texas-holdem-poker/scripts/state_views.py`

- [ ] **Step 1: Write failing public-data, clamp, and decay tests**

```python
# test_npc_memory.py
import unittest
from npc_memory import NPCMemory, update_memory, effective_parameter, decay_memory


class TestNPCMemory(unittest.TestCase):
    def test_updates_from_public_action_and_showdown_events(self):
        events = [
            {"type": "action", "player": "You", "street": "preflop", "action": "raise", "amount_added": 30},
            {"type": "action", "player": "You", "street": "flop", "action": "fold", "faced_bet": True},
            {"type": "showdown", "player": "You", "hand_group": "strong", "cards_revealed": True},
        ]
        memory = update_memory(NPCMemory(), events)
        self.assertEqual(memory.players["You"].preflop_raise_opportunities, 1)
        self.assertEqual(memory.players["You"].fold_to_bet_opportunities, 1)
        self.assertEqual(memory.players["You"].revealed_showdowns, 1)

    def test_effective_value_is_clamped_to_fifteen_percent(self):
        memory = NPCMemory(adjustments={"weak_hand_pressure": 99.0})
        self.assertAlmostEqual(effective_parameter(.40, "weak_hand_pressure", memory, .50), .46)

    def test_decay_reduces_adjustment_magnitude(self):
        memory = NPCMemory(adjustments={"pressure_resistance": -.10})
        decayed = decay_memory(memory, factor=.90)
        self.assertAlmostEqual(decayed.adjustments["pressure_resistance"], -.09)
```

- [ ] **Step 2: Run focused tests and confirm missing memory module**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_memory`

Expected: import error for `npc_memory`.

- [ ] **Step 3: Implement aggregate-only memory and bounded effective parameters**

```python
# npc_memory.py
from dataclasses import dataclass, field


MAX_RELATIVE_SHIFT = 0.15

@dataclass
class OpponentStats:
    preflop_raise_opportunities: float = 0.0
    preflop_raises: float = 0.0
    fold_to_bet_opportunities: float = 0.0
    folds_to_bet: float = 0.0
    revealed_showdowns: float = 0.0

@dataclass
class NPCMemory:
    players: dict[str, OpponentStats] = field(default_factory=dict)
    adjustments: dict[str, float] = field(default_factory=dict)


def effective_parameter(base, key, memory, adaptation_rate):
    requested = memory.adjustments.get(key, 0.0) * adaptation_rate
    limit = abs(base) * MAX_RELATIVE_SHIFT
    return max(0.0, min(1.0, base + max(-limit, min(limit, requested))))
```

Use only the allow-listed public event fields. Update opportunity counters as well as outcomes, use smoothed rates to avoid single-hand overreaction, and never accept raw state, deck, private trace, unrevealed hole cards, or another NPC's private memory. Apply decay after each completed hand and discard negligible adjustments below `1e-6`.

- [ ] **Step 4: Run memory, privacy, and full regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_npc_memory test_state_views`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/npc_memory.py skills/texas-holdem-poker/scripts/test_npc_memory.py skills/texas-holdem-poker/scripts/npc_strategy.py skills/texas-holdem-poker/scripts/state_views.py
git commit -m "feat: add bounded public-only npc adaptation"
```

### Task 6: Add 10,000-decision statistical acceptance and tuning report

**Files:**
- Create: `skills/texas-holdem-poker/scripts/simulate_strategy.py`
- Create: `skills/texas-holdem-poker/scripts/test_strategy_statistics.py`
- Modify: `skills/texas-holdem-poker/scripts/npc_profiles.py`
- Modify: `skills/texas-holdem-poker/scripts/npc_strategy.py`

- [ ] **Step 1: Add failing fixed-seed acceptance tests**

```python
# test_strategy_statistics.py
import unittest
from simulate_strategy import run_scenarios


class TestStrategyStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_scenarios(decisions=10_000, seed=20260827)

    def test_some_profiles_raise_unopened_pots_at_visible_rate(self):
        rates = self.report["unopened_preflop"]["raise_rate_by_profile"]
        self.assertTrue(any(.12 <= rate <= .45 for rate in rates.values()))

    def test_action_distributions_overlap_for_each_strength_group(self):
        for distribution in self.report["postflop_overlap"].values():
            active = [rate for rate in distribution.values() if rate >= .03]
            self.assertGreaterEqual(len(active), 2)

    def test_strong_hands_sometimes_delay_and_draws_sometimes_attack(self):
        self.assertGreaterEqual(self.report["strong_hand"]["passive_rate"], .08)
        self.assertGreaterEqual(self.report["draw"]["aggressive_rate"], .12)

    def test_profiles_have_measurably_different_long_run_frequencies(self):
        vectors = list(self.report["frequency_vectors"].values())
        max_gap = max(abs(a[0] - b[0]) for a in vectors for b in vectors)
        self.assertGreaterEqual(max_gap, .08)
```

- [ ] **Step 2: Run the statistical tests and capture initial failures**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_strategy_statistics`

Expected: import error for `simulate_strategy`, followed by threshold failures until calibrated.

- [ ] **Step 3: Implement deterministic scenarios and machine-readable report**

```python
# simulate_strategy.py
def run_scenarios(decisions=10_000, seed=20260827):
    scenarios = build_representative_scenarios()
    counts = simulate_profiles(scenarios, decisions=decisions, seed=seed)
    return summarize_counts(counts)


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260827)
    args = parser.parse_args()
    print(json.dumps(run_scenarios(args.decisions, args.seed), indent=2, sort_keys=True))
```

The scenario matrix must include early/late unopened preflop pots, facing a raise, strong postflop hand, marginal made hand, weak hand with and without initiative, live draw, shallow stack, and facing small/large bets. Count legal actions and sizing buckets per profile and strength group. Keep thresholds broad enough to test design properties rather than exact implementation accidents.

- [ ] **Step 4: Tune only profile centers and documented weight coefficients**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 skills/texas-holdem-poker/scripts/simulate_strategy.py --decisions 10000 --seed 20260827`

Expected: JSON report with each scenario, profile, action frequency, and sizing frequency.

Adjust named constants in `npc_profiles.py` and `npc_strategy.py` until every acceptance range passes. Do not special-case the test seed or scenario names.

- [ ] **Step 5: Run statistical tests twice and compare output hashes**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_strategy_statistics`

Expected: `OK`.

Run twice: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 skills/texas-holdem-poker/scripts/simulate_strategy.py --decisions 10000 --seed 20260827`

Expected: byte-identical JSON output.

- [ ] **Step 6: Run the complete suite and commit**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

```bash
git add skills/texas-holdem-poker/scripts/simulate_strategy.py skills/texas-holdem-poker/scripts/test_strategy_statistics.py skills/texas-holdem-poker/scripts/npc_profiles.py skills/texas-holdem-poker/scripts/npc_strategy.py
git commit -m "test: validate npc mixed strategy frequencies"
```

## Plan Verification

- [ ] Run `git diff --check` and resolve every whitespace error.
- [ ] Run `rg -n "TODO|TBD|FIXME|XXX|implement later|similar to" skills/texas-holdem-poker/scripts` and resolve every hit introduced by this plan.
- [ ] Confirm repeated fixed-seed reports are byte-identical.
- [ ] Confirm the report contains 10,000 decisions and no selected action is outside its observation's legal set.
- [ ] Inspect player/public JSON and prove profile, memory, trace, probability, and RNG-draw keys are absent.
- [ ] Confirm at least one representative profile has visible unopened-pot initiative and every tested hand-strength group has action overlap.
- [ ] Record the final statistical thresholds and report output with the branch handoff so future tuning can identify behavioral drift.
