# Poker Rules and Auditability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the poker engine a deterministic, privacy-safe, auditable rules authority with correct action order, all-in handling, pots, payouts, and state persistence.

**Architecture:** Keep `PokerEngine` as the single rules state machine, but move viewer-specific serialization to `state_views.py`. Every command loads or migrates schema v2 state, applies one validated transition to a deep copy, checks invariants, appends immutable public events, and atomically replaces the state file only after success.

**Tech Stack:** Python 3 standard library, `unittest`, JSON state files.

**Spec:** `docs/superpowers/specs/2026-08-27-poker-skill-v2-design.md`

## Global Constraints

- Preserve the existing evaluator API and legacy CLI commands: `init`, `action`, `next_hand`, and `show`.
- Do not add third-party runtime dependencies.
- Treat chips as integers and define raise amounts as the player's target total for the current street.
- Keep private hole cards, deck order, NPC profiles, memories, and decision traces out of public events and public/player views.
- Run the full regression command after every task: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`.
- Commit after each green task; do not combine unrelated refactors.

## File Map

- Modify `skills/texas-holdem-poker/scripts/poker_engine.py`: schema migration, state transitions, legal actions, all-in rules, positions, settlement, invariants, events, and atomic persistence.
- Create `skills/texas-holdem-poker/scripts/state_views.py`: construct public, player, NPC, and debug views without mutating engine state.
- Modify `skills/texas-holdem-poker/scripts/test_poker.py`: preserve evaluator regressions and adapt existing engine assertions to schema v2 fields.
- Create `skills/texas-holdem-poker/scripts/test_engine_actions.py`: legal-action, all-in, raise reopening, and street-order tests.
- Create `skills/texas-holdem-poker/scripts/test_engine_history.py`: migration, event ledger, payout, invariant, and atomic-save tests.
- Create `skills/texas-holdem-poker/scripts/test_state_views.py`: privacy and viewer-projection tests.

---

### Task 1: Add schema v2 initialization and backward-compatible migration

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Create: `skills/texas-holdem-poker/scripts/test_engine_history.py`

- [ ] **Step 1: Write failing migration and initialization tests**

```python
# test_engine_history.py
import json
import random
import tempfile
import unittest
from pathlib import Path

from poker_engine import PokerEngine


class TestSchemaV2(unittest.TestCase):
    def test_new_game_has_replay_and_session_metadata(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=19)
        self.assertEqual(engine.state["schema_version"], 2)
        self.assertEqual(engine.state["rng_seed"], 19)
        self.assertEqual(engine.state["initial_total_chips"], 3000)
        self.assertTrue(engine.state["game_id"])
        self.assertEqual(engine.state["event_log"], [])
        self.assertEqual(engine.state["hand_summaries"], [])
        self.assertEqual(engine.state["session_preferences"]["auto_next_hand"], True)

    def test_load_migrates_v1_without_changing_chip_total(self):
        old = {
            "players": [
                {"name": "You", "chips": 990, "current_bet": 10},
                {"name": "Alice", "chips": 995, "current_bet": 5},
            ],
            "pot": 0,
            "hand_count": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            engine = PokerEngine(state_file=path)
            engine.load_state()
        self.assertEqual(engine.state["schema_version"], 2)
        self.assertEqual(engine.state["initial_total_chips"], 2000)
        self.assertEqual(sum(p["chips"] + p["current_bet"] for p in engine.state["players"]), 2000)
```

- [ ] **Step 2: Run the focused tests and confirm the expected failure**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestSchemaV2`

Expected: errors for unsupported `state_file` / `rng_seed` arguments and missing `schema_version`.

- [ ] **Step 3: Implement constructor injection, v2 defaults, and idempotent migration**

```python
# poker_engine.py
from pathlib import Path
from uuid import uuid4

SCHEMA_VERSION = 2
DEFAULT_SESSION_PREFERENCES = {
    "auto_next_hand": True,
    "continue_after_fold": True,
    "show_stacks_after_hand": True,
}

class PokerEngine:
    def __init__(self, state_file=None):
        self.state_file = Path(state_file or os.environ.get("POKER_STATE_FILE") or self.STATE_FILE)
        self.state = {}

    def migrate_state(self, state):
        if state.get("schema_version", 1) > SCHEMA_VERSION:
            raise ValueError("state schema is newer than this engine")
        state.setdefault("game_id", str(uuid4()))
        state.setdefault("rng_seed", 0)
        state.setdefault("event_log", [])
        state.setdefault("hand_summaries", [])
        state.setdefault("session_preferences", dict(DEFAULT_SESSION_PREFERENCES))
        state["initial_total_chips"] = state.get(
            "initial_total_chips",
            sum(p.get("chips", 0) + p.get("current_bet", 0) for p in state.get("players", []))
            + state.get("pot", 0),
        )
        state["schema_version"] = SCHEMA_VERSION
        return state
```

Update `init_game(player_names, rng_seed=None)` to use a local `random.Random(rng_seed)`, persist the seed, and initialize all schema v2 fields before dealing.

- [ ] **Step 4: Run focused and legacy tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestSchemaV2`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 skills/texas-holdem-poker/scripts/test_poker.py`

Expected: 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_history.py
git commit -m "feat: migrate poker state to schema v2"
```

### Task 2: Add immutable events, hand summaries, invariants, and atomic saves

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Modify: `skills/texas-holdem-poker/scripts/test_engine_history.py`

- [ ] **Step 1: Add failing ledger, rollback, and invariant tests**

```python
# append to test_engine_history.py
class TestPersistenceAndHistory(unittest.TestCase):
    def test_action_appends_complete_public_event(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=3)
        actor = engine.get_current_player_name()
        engine.process_action(actor, "call")
        event = engine.state["event_log"][-1]
        self.assertEqual(event["event_id"], 1)
        self.assertEqual(event["type"], "action")
        self.assertEqual(event["hand_count"], 1)
        self.assertEqual(event["player"], actor)
        self.assertIn("street", event)
        self.assertIn("amount_added", event)
        self.assertIn("street_total", event)
        self.assertIn("stack_after", event)
        self.assertIn("pot_total", event)
        self.assertIn("next_player", event)

    def test_invalid_saved_transition_keeps_original_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            engine = PokerEngine(state_file=path)
            engine.init_game(["You", "Alice", "Bob"], rng_seed=4)
            engine.save_state()
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                engine.apply_and_save(lambda state: state["players"][0].update(chips=-1))
            self.assertEqual(path.read_bytes(), before)

    def test_invariant_rejects_duplicate_cards(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=5)
        engine.state["players"][1]["hole_cards"][0] = engine.state["players"][0]["hole_cards"][0]
        with self.assertRaisesRegex(ValueError, "duplicate card"):
            engine.validate_invariants()
```

- [ ] **Step 2: Run focused tests and confirm missing APIs**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestPersistenceAndHistory`

Expected: failures for absent events, `apply_and_save`, or `validate_invariants`.

- [ ] **Step 3: Implement the transaction boundary and public event format**

```python
# poker_engine.py
import copy
import os
import tempfile

def pot_total(self, state=None):
    state = state or self.state
    return state.get("pot", 0) + sum(p.get("current_bet", 0) for p in state.get("players", []))

def append_event(self, *, player, action, amount_added, state=None):
    state = state or self.state
    actor = next(p for p in state["players"] if p["name"] == player)
    state["event_log"].append({
        "event_id": len(state["event_log"]) + 1,
        "type": "action",
        "hand_count": state["hand_count"],
        "street": state["round"],
        "player": player,
        "action": action,
        "amount_added": amount_added,
        "street_total": actor["current_bet"],
        "stack_after": actor["chips"],
        "pot_total": self.pot_total(state),
        "next_player": self.get_current_player_name(state),
    })

def apply_and_save(self, transition):
    original = self.state
    candidate = copy.deepcopy(original)
    self.state = candidate
    try:
        transition(candidate)
        self.validate_invariants(candidate)
        self.save_state_atomic(candidate)
    except Exception:
        self.state = original
        raise
```

`save_state_atomic` must write JSON to a temporary file in `state_file.parent`, flush and `os.fsync`, then call `os.replace`. `validate_invariants` must check chip conservation, non-negative chip/bet/contribution values, unique dealt cards, non-decreasing highest bet within a transition, valid current actor, and no current actor after hand completion. Archive hand-start stacks at deal time and append a hand summary before the next hand clears showdown data. Use the same monotonic event sequence for `action`, `street`, `uncalled_return`, `showdown_player`, `pot_award`, `hand_finished`, `elimination`, and `tournament_finished` events; each event type has an explicit public allow-list.

- [ ] **Step 4: Prove event and state error paths**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestPersistenceAndHistory`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_history.py
git commit -m "feat: add atomic poker ledger and invariants"
```

### Task 3: Centralize legal actions and implement dedicated all-in semantics

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Create: `skills/texas-holdem-poker/scripts/test_engine_actions.py`

- [ ] **Step 1: Write failing legal-action and all-in tests**

```python
# test_engine_actions.py
import unittest
from poker_engine import PokerEngine


def configure_action_state(engine, *, current, highest, last_full_raise, players, acted=()):
    engine.state["current_player"] = next(
        index for index, player in enumerate(engine.state["players"])
        if player["name"] == current
    )
    engine.state["current_round_highest_bet"] = highest
    engine.state["last_raise_increment"] = last_full_raise
    engine.state["raise_closed_for"] = []
    for player in engine.state["players"]:
        chips, street_bet = players[player["name"]]
        player.update(
            chips=chips, current_bet=street_bet, total_bet_in_hand=street_bet,
            has_acted=player["name"] in acted, folded=False, all_in=False,
        )
    engine.state["initial_total_chips"] = engine.pot_total() + sum(
        player["chips"] for player in engine.state["players"]
    )


class TestLegalActions(unittest.TestCase):
    def setUp(self):
        self.engine = PokerEngine()
        self.engine.init_game(["You", "Alice", "Bob"], rng_seed=7)

    def test_zero_cost_call_is_normalized_to_check(self):
        actor = self.engine.state["players"][self.engine.state["current_player"]]
        actor["current_bet"] = self.engine.state["current_round_highest_bet"]
        self.engine.process_action(actor["name"], "call")
        self.assertEqual(self.engine.state["event_log"][-1]["action"], "check")

    def test_short_all_in_does_not_lower_highest_bet_or_reopen_raise(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=60,
            players={"You": (30, 80), "Alice": (900, 100), "Bob": (900, 100)},
            acted={"Alice", "Bob"},
        )
        self.engine.process_action("You", "all_in")
        self.assertEqual(self.engine.state["current_round_highest_bet"], 110)
        self.assertEqual(self.engine.legal_actions("Alice")["can_raise"], False)

    def test_all_in_can_be_call_or_full_raise(self):
        configure_action_state(
            self.engine,
            current="You", highest=100, last_full_raise=50,
            players={"You": (70, 30), "Alice": (900, 100), "Bob": (900, 100)},
        )
        self.engine.process_action("You", "all_in")
        self.assertEqual(self.engine.state["event_log"][-1]["action"], "all_in_call")
```

The fixture helper is test-facing state setup, not production CLI behavior.

- [ ] **Step 2: Run the focused tests and confirm failure**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_actions.TestLegalActions`

Expected: missing `legal_actions`, missing `pot_total`, or unsupported `all_in`.

- [ ] **Step 3: Implement one legal-action source of truth**

```python
# poker_engine.py
def legal_actions(self, player_name):
    player = self.player_by_name(player_name)
    to_call = max(0, self.state["current_round_highest_bet"] - player["current_bet"])
    max_raise_to = player["current_bet"] + player["chips"]
    min_raise_to = self.state["current_round_highest_bet"] + self.state["last_raise_increment"]
    can_raise = (
        player_name not in self.state.get("raise_closed_for", [])
        and max_raise_to >= min_raise_to
    )
    actions = ["fold", "call" if to_call else "check"]
    if can_raise:
        actions.append("raise")
    if player["chips"]:
        actions.append("all_in")
    return {
        "actions": actions,
        "to_call": min(to_call, player["chips"]),
        "min_raise_to": min_raise_to if can_raise else None,
        "max_raise_to": max_raise_to,
        "can_raise": can_raise,
    }
```

Route `check`, `call`, `raise`, and `all_in` through this metadata. For all-in, compare the target total with the old highest bet: below/equal means `all_in_call`; above by less than `last_raise_increment` means `all_in_raise_short` and does not reset `has_acted`; at or above a full increment means `all_in_raise` and reopens action. Reject normal raises below `min_raise_to` or above `max_raise_to` before changing chips.

- [ ] **Step 4: Run action and regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_actions`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_actions.py
git commit -m "fix: enforce poker action and all-in rules"
```

### Task 4: Correct heads-up positions and betting-round completion

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Modify: `skills/texas-holdem-poker/scripts/test_engine_actions.py`
- Modify: `skills/texas-holdem-poker/scripts/test_poker.py`

- [ ] **Step 1: Add failing heads-up and premature-street tests**

```python
# append to test_engine_actions.py
class TestOrderAndStreetProgression(unittest.TestCase):
    def test_heads_up_button_posts_small_blind_and_acts_first_preflop(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice"], rng_seed=11, dealer_button=0)
        self.assertEqual(engine.state["small_blind_index"], 0)
        self.assertEqual(engine.state["big_blind_index"], 1)
        self.assertEqual(engine.state["current_player"], 0)
        engine.process_action("You", "call")
        engine.process_action("Alice", "check")
        self.assertEqual(engine.state["round"], "flop")
        self.assertEqual(engine.state["current_player"], 1)

    def test_big_blind_must_act_before_flop_when_action_is_unraised(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=12, dealer_button=0)
        engine.process_action("You", "call")
        engine.process_action("Alice", "call")
        self.assertEqual(engine.state["round"], "preflop")
        self.assertEqual(engine.get_current_player_name(), "Bob")
```

- [ ] **Step 2: Run and verify wrong order or unsupported deterministic button**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_actions.TestOrderAndStreetProgression`

Expected: a heads-up blind/action assertion fails or `dealer_button` is unsupported.

- [ ] **Step 3: Implement explicit position derivation and a single settlement predicate**

```python
# poker_engine.py
def position_indices(self):
    live = self.live_player_indices()
    button = self.state["dealer_button"]
    if len(live) == 2:
        small_blind = button
        big_blind = self.next_live_index(button)
        preflop_first = button
        postflop_first = big_blind
    else:
        small_blind = self.next_live_index(button)
        big_blind = self.next_live_index(small_blind)
        preflop_first = self.next_live_index(big_blind)
        postflop_first = small_blind
    return small_blind, big_blind, preflop_first, postflop_first

def betting_round_complete(self):
    actors = [p for p in self.state["players"] if self.can_act(p)]
    if not actors:
        return True
    highest = self.state["current_round_highest_bet"]
    return all(p["has_acted"] and p["current_bet"] == highest for p in actors)
```

Use live-seat traversal everywhere; never use raw `(index + 1) % len(players)` for position rules. Only `betting_round_complete` may advance a street. On a new street, reset `has_acted`, street bets, highest bet, last full raise to the big blind, and `raise_closed_for`, then append one `street` event containing only the newly public cards.

- [ ] **Step 4: Run order, flow, and full regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_actions.TestOrderAndStreetProgression`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_actions.py skills/texas-holdem-poker/scripts/test_poker.py
git commit -m "fix: enforce poker positions and street order"
```

### Task 5: Make pot accounting, refunds, side pots, and payouts explicit

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Modify: `skills/texas-holdem-poker/scripts/test_engine_history.py`
- Modify: `skills/texas-holdem-poker/scripts/test_poker.py`

- [ ] **Step 1: Add failing accounting tests**

```python
# append to test_engine_history.py
def configure_showdown_state(engine, contributions, hole_cards, community_cards, dealer_button=0):
    names = list(contributions)
    engine.init_game(names, rng_seed=20, dealer_button=dealer_button)
    engine.state.update(
        round="showdown", community_cards=list(community_cards),
        pot=sum(contributions.values()), current_player=-1,
    )
    for player in engine.state["players"]:
        invested = contributions[player["name"]]
        player.update(
            hole_cards=list(hole_cards[player["name"]]), chips=1000 - invested,
            current_bet=0, total_bet_in_hand=invested, folded=False,
            all_in=invested == 1000,
        )
    engine.state["initial_total_chips"] = len(names) * 1000


class TestPotAccounting(unittest.TestCase):
    def test_pot_total_includes_unsettled_street_bets(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=21, dealer_button=0)
        self.assertEqual(engine.pot_total(), 15)

    def test_uncalled_excess_is_returned_before_side_pots(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 500, "Alice": 300, "Bob": 100},
            hole_cards={"You": ["As", "Ks"], "Alice": ["Qc", "Qh"], "Bob": ["2c", "2d"]},
            community_cards=["Qs", "Js", "10s", "3c", "4d"],
        )
        result = engine.execute_showdown()
        self.assertEqual(result["uncalled_returns"]["You"], 200)
        self.assertEqual(sum(result["gross_payouts"].values()), 900)
        self.assertEqual(result["net_results"]["You"], 0)
        self.assertEqual(result["net_results"]["Alice"], 100)
        self.assertEqual(result["net_results"]["Bob"], -100)

    def test_split_pot_odd_chip_follows_button_order(self):
        engine = PokerEngine()
        configure_showdown_state(
            engine,
            contributions={"You": 5, "Alice": 5, "Bob": 5},
            hole_cards={"You": ["Ah", "2c"], "Alice": ["Ad", "3c"], "Bob": ["Kc", "Qd"]},
            community_cards=["9s", "9h", "5d", "6d", "7c"],
            dealer_button=2,
        )
        result = engine.execute_showdown()
        self.assertEqual(result["gross_payouts"]["You"], 8)
        self.assertEqual(result["gross_payouts"]["Alice"], 7)
```

- [ ] **Step 2: Run focused accounting tests and confirm failures**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestPotAccounting`

Expected: missing structured payout fields and incorrect uncalled return / odd-chip behavior.

- [ ] **Step 3: Implement contribution tiers and structured result fields**

```python
# poker_engine.py
def build_side_pots(self, contributions, eligible_names):
    levels = sorted({amount for amount in contributions.values() if amount > 0})
    previous = 0
    pots = []
    for level in levels:
        contributors = [name for name, amount in contributions.items() if amount >= level]
        amount = (level - previous) * len(contributors)
        eligible = [name for name in contributors if name in eligible_names]
        pots.append({"amount": amount, "contributors": contributors, "eligible": eligible})
        previous = level
    return pots
```

Before building contested pots, return any contribution above the second-highest contribution to its owner as `uncalled_returns`. Allocate each contested tier only among eligible non-folded players. Allocate odd chips one at a time beginning with the first winning seat left of the button. Return and persist `gross_payouts`, `invested`, `uncalled_returns`, `net_results`, `side_pots`, and `winners`; assert gross payouts equal all contributions. Append public return, reveal, award, and `hand_finished` events in settlement order. The all-others-folded path appends awards and `hand_finished` without any hole-card reveal event.

- [ ] **Step 4: Run accounting, existing side-pot, and full tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestPotAccounting test_poker.TestPokerEngine.test_side_pots`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_history.py skills/texas-holdem-poker/scripts/test_poker.py
git commit -m "fix: make poker payouts auditable"
```

### Task 6: Add strict viewer projections and showdown privacy

**Files:**
- Create: `skills/texas-holdem-poker/scripts/state_views.py`
- Create: `skills/texas-holdem-poker/scripts/test_state_views.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`

- [ ] **Step 1: Write failing projection and leakage tests**

```python
# test_state_views.py
import json
import unittest
from poker_engine import PokerEngine
from state_views import public_view, player_view, npc_view


class TestStateViews(unittest.TestCase):
    def setUp(self):
        self.engine = PokerEngine()
        self.engine.init_game(["You", "Alice", "Bob"], rng_seed=31)

    def test_player_sees_only_own_cards_before_showdown(self):
        view = player_view(self.engine.state, "You")
        visible = {p["name"]: p.get("hole_cards") for p in view["players"]}
        self.assertEqual(visible["You"], self.engine.player_by_name("You")["hole_cards"])
        self.assertIsNone(visible["Alice"])

    def test_fold_win_does_not_reveal_any_opponent_cards(self):
        self.engine.state["round"] = "finished"
        self.engine.state["finish_reason"] = "all_others_folded"
        rendered = json.dumps(player_view(self.engine.state, "You"))
        self.assertNotIn(str(self.engine.player_by_name("Alice")["hole_cards"]), rendered)

    def test_public_payload_excludes_private_strategy_and_deck(self):
        self.engine.player_by_name("Alice")["profile"] = {"volatility": 0.9}
        self.engine.player_by_name("Alice")["memory"] = {"You": {"fold_rate": 0.8}}
        rendered = json.dumps(public_view(self.engine.state))
        self.assertNotIn("volatility", rendered)
        self.assertNotIn("memory", rendered)
        self.assertNotIn("deck", rendered)

    def test_npc_view_adds_only_that_npc_private_fields(self):
        self.engine.player_by_name("Alice")["profile"] = {"volatility": 0.4}
        view = npc_view(self.engine.state, "Alice")
        self.assertEqual(view["private"]["hole_cards"], self.engine.player_by_name("Alice")["hole_cards"])
        self.assertNotIn("hole_cards", view["players_by_name"]["Bob"])
```

- [ ] **Step 2: Run view tests and confirm the module is absent**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_state_views`

Expected: import error for `state_views`.

- [ ] **Step 3: Implement allow-list projections**

```python
# state_views.py
PUBLIC_PLAYER_FIELDS = (
    "name", "chips", "current_bet", "folded", "all_in", "eliminated", "last_action"
)

def public_view(state):
    view = {
        "schema_version": state["schema_version"],
        "game_id": state["game_id"],
        "hand_count": state["hand_count"],
        "round": state["round"],
        "community_cards": list(state["community_cards"]),
        "pot_total": state.get("pot", 0) + sum(p["current_bet"] for p in state["players"]),
        "players": [{key: p.get(key) for key in PUBLIC_PLAYER_FIELDS} for p in state["players"]],
        "events": [dict(event) for event in state.get("event_log", [])],
    }
    if state.get("finish_reason") == "showdown":
        shown = {row["name"]: row["hole_cards"] for row in state["showdown_results"]}
        for player in view["players"]:
            if player["name"] in shown:
                player["hole_cards"] = shown[player["name"]]
    return view

def player_view(state, viewer):
    view = public_view(state)
    own_cards = next(p["hole_cards"] for p in state["players"] if p["name"] == viewer)
    next(p for p in view["players"] if p["name"] == viewer)["hole_cards"] = list(own_cards)
    return view
```

Implement `npc_view` by composing the public allow-list with a separate `private` object for only the named NPC's cards/profile/memory/legal actions. Implement `debug_view` as an explicit deep copy used only by tests and a `--debug` CLI flag. Replace `print_state_json` internals with `player_view(self.state, viewer)`; default legacy viewer is `You`.

- [ ] **Step 4: Run privacy and complete regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_state_views`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/state_views.py skills/texas-holdem-poker/scripts/test_state_views.py skills/texas-holdem-poker/scripts/poker_engine.py
git commit -m "fix: enforce poker state visibility boundaries"
```

### Task 7: Return structured errors, preserve final hand data, and run randomized invariant coverage

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`
- Modify: `skills/texas-holdem-poker/scripts/test_engine_history.py`
- Modify: `skills/texas-holdem-poker/scripts/test_engine_actions.py`

- [ ] **Step 1: Add failing failure-response, final archive, and random-walk tests**

```python
# append to test_engine_history.py
def configure_finished_tournament(engine):
    engine.init_game(["You", "Alice", "Bob"], rng_seed=40, dealer_button=0)
    engine.state.update(
        round="finished", current_player=-1, finish_reason="showdown",
        tournament_finished=True,
        showdown_results=[{
            "name": "You", "hole_cards": ["As", "Ks"],
            "hand_rank_name": "Straight Flush", "gross_payout": 30,
            "invested": 10, "uncalled_return": 0, "net_result": 20,
        }],
    )


def run_legal_random_walk(engine, seed, max_actions):
    rng = random.Random(seed)
    for _ in range(max_actions):
        if engine.state["round"] == "finished":
            if engine.state.get("tournament_finished"):
                break
            engine.start_next_hand()
        actor = engine.get_current_player_name()
        legal = engine.legal_actions(actor)
        action = rng.choice(legal["actions"])
        amount = 0
        if action == "raise":
            amount = rng.randint(legal["min_raise_to"], legal["max_raise_to"])
        engine.process_action(actor, action, amount)
        engine.validate_invariants()


class TestEngineHardening(unittest.TestCase):
    def test_error_payload_contains_retryable_legal_actions(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=41)
        actor = engine.get_current_player_name()
        result = engine.try_action(actor, "raise", 1)
        self.assertEqual(result["ok"], False)
        self.assertIn("error", result)
        self.assertIn("legal_actions", result)
        self.assertEqual(engine.get_current_player_name(), actor)

    def test_start_next_hand_archives_final_showdown_first(self):
        engine = PokerEngine()
        configure_finished_tournament(engine)
        showdown = engine.state["showdown_results"]
        engine.start_next_hand()
        self.assertEqual(engine.state["hand_summaries"][-1]["showdown_results"], showdown)
        self.assertEqual(engine.state["showdown_results"], showdown)

    def test_seeded_legal_random_walk_preserves_invariants(self):
        engine = PokerEngine()
        engine.init_game(["You", "A", "B", "C", "D", "E"], rng_seed=43)
        run_legal_random_walk(engine, seed=99, max_actions=5000)
        engine.validate_invariants()
```

- [ ] **Step 2: Run hardening tests and confirm missing structured APIs**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestEngineHardening`

Expected: missing `try_action`, archive failure, or random-walk helper.

- [ ] **Step 3: Implement structured action results and final-state preservation**

```python
# poker_engine.py
def try_action(self, player_name, action_type, amount=0):
    try:
        self.process_action(player_name, action_type, amount)
        from state_views import player_view
        return {"ok": True, "state": player_view(self.state, player_name)}
    except ValueError as error:
        legal = self.legal_actions(player_name) if player_name == self.get_current_player_name() else None
        return {
            "ok": False,
            "error": {"code": "INVALID_ACTION", "message": str(error)},
            "legal_actions": legal,
            "retryable": True,
        }
```

Make `start_next_hand` archive the current hand before clearing transient fields. If one or fewer players retain chips, set `tournament_finished=True`, retain the last showdown and end stacks, and do not deal. Keep `run_legal_random_walk` in the test module as a reusable helper driven only by `legal_actions`, not as production game behavior. Update CLI exception output to the same structured error shape and keep non-zero exit status.

- [ ] **Step 4: Run hardening, CLI smoke, and full suite**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_engine_history.TestEngineHardening`

Expected: `OK`.

Run: `tmp_state=$(mktemp); POKER_STATE_FILE="$tmp_state" python3 skills/texas-holdem-poker/scripts/poker_engine.py init --players You,Alice,Bob --seed 41`

Expected: JSON contains `"schema_version": 2`, `"pot_total": 15`, and no opponent hole cards.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_engine.py skills/texas-holdem-poker/scripts/test_engine_history.py skills/texas-holdem-poker/scripts/test_engine_actions.py
git commit -m "test: harden poker engine transitions"
```

## Plan Verification

- [ ] Run `git diff --check` and resolve every whitespace error.
- [ ] Run `rg -n "TODO|TBD|FIXME|XXX|implement later|similar to" skills/texas-holdem-poker/scripts` and resolve every hit introduced by this plan.
- [ ] Run the full test command and record the passing count in the branch handoff.
- [ ] Confirm the schema v2 migration test proves chip totals are unchanged.
- [ ] Confirm the privacy suite proves fold wins do not reveal cards and public JSON contains no private strategy fields.
- [ ] Confirm the random-walk test covers at least 5,000 legal actions without invariant failure.
