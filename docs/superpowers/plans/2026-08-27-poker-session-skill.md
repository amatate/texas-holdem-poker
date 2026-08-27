# Poker Session and Skill Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn one user poker command into a complete, leak-free session step that executes every intervening NPC action, returns a full public action packet, auto-deals the next hand when configured, and renders the information the player needs to follow the table.

**Architecture:** Add `PokerSession` above the completed rules and NPC layers. It parses one normalized human action, submits it to `PokerEngine`, repeatedly builds private NPC observations and submits their decisions until the player must act or the hand/tournament ends, then projects events through `state_views`. A cursor makes every packet complete without duplicating old actions. The skill calls this API and renders only the returned player packet.

**Tech Stack:** Python 3 standard library, `argparse`, JSON, `unittest`, subprocess-based CLI smoke tests.

**Spec:** `docs/superpowers/specs/2026-08-27-poker-skill-v2-design.md`

## Global Constraints

- Execute the rules/auditability and NPC strategy plans first.
- Never let the language model invent, skip, reorder, or summarize away an NPC action.
- The session layer may call the engine and strategy interfaces; it may not mutate chips, cards, bets, or winners directly.
- Continue simulating public play after the human folds until the hand ends.
- Reveal hole cards only through `player_view` showdown rules.
- Return all public events since the caller's cursor exactly once and in ascending `event_id` order.
- Default `auto_next_hand`, `continue_after_fold`, and `show_stacks_after_hand` to true; persist explicit user changes.
- A finished tournament never auto-deals.
- Keep legacy engine CLI commands working while making the session CLI the skill's normal entry point.
- Run the complete suite after every task: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`.

## File Map

- Create `skills/texas-holdem-poker/scripts/poker_session.py`: action parsing, session result type, NPC loop, cursor, auto-next behavior, CLI.
- Create `skills/texas-holdem-poker/scripts/session_render.py`: stable JSON-to-text rendering for public action packets, showdowns, and end stacks.
- Create `skills/texas-holdem-poker/scripts/test_poker_session.py`: parser, action completeness, fold continuation, auto-next, privacy, and structured-error tests.
- Create `skills/texas-holdem-poker/scripts/test_session_e2e.py`: subprocess CLI, replay, and 5–8 player tournament tests.
- Modify `skills/texas-holdem-poker/scripts/poker_engine.py`: expose stable session-facing methods without changing rules ownership.
- Modify `skills/texas-holdem-poker/SKILL.md`: replace manual NPC improvisation with session commands and complete rendering contract.
- Modify `README.md`: document V2 architecture, CLI examples, deterministic replay, tests, and privacy boundary.
- Create `docs/playtests/2026-08-27-v2-playtest.md`: 6-player 50-hand human acceptance log and tuning decisions.

---

### Task 1: Normalize human action input and return structured session results

**Files:**
- Create: `skills/texas-holdem-poker/scripts/poker_session.py`
- Create: `skills/texas-holdem-poker/scripts/test_poker_session.py`

- [ ] **Step 1: Write failing action parser and result-shape tests**

```python
# test_poker_session.py
import unittest
from poker_session import HumanAction, SessionResult, parse_human_action


def make_session_result(**overrides):
    values = {
        "ok": True, "public_state": {}, "actions_since_cursor": (),
        "legal_actions": None, "hand_finished": False,
        "tournament_finished": False, "next_hand_started": False,
        "cursor": 0, "error": None,
    }
    values.update(overrides)
    return SessionResult(**values)


class TestHumanActionParsing(unittest.TestCase):
    def test_parses_supported_user_phrases(self):
        self.assertEqual(parse_human_action("call"), HumanAction("call", None))
        self.assertEqual(parse_human_action("check"), HumanAction("check", None))
        self.assertEqual(parse_human_action("fold"), HumanAction("fold", None))
        self.assertEqual(parse_human_action("raise 100"), HumanAction("raise", 100))
        self.assertEqual(parse_human_action("raise100"), HumanAction("raise", 100))
        self.assertEqual(parse_human_action("all in"), HumanAction("all_in", None))
        self.assertEqual(parse_human_action("allin"), HumanAction("all_in", None))

    def test_raise_without_amount_returns_retryable_error(self):
        with self.assertRaisesRegex(ValueError, "raise amount is required"):
            parse_human_action("raise")

    def test_session_result_serializes_required_packet_fields(self):
        result = make_session_result()
        payload = result.to_dict()
        self.assertEqual(
            set(payload),
            {"ok", "public_state", "actions_since_cursor", "legal_actions",
             "hand_finished", "tournament_finished", "next_hand_started", "cursor", "error"},
        )
```

- [ ] **Step 2: Run focused tests and confirm missing session module**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestHumanActionParsing`

Expected: import error for `poker_session`.

- [ ] **Step 3: Implement strict normalized types and parser**

```python
# poker_session.py
from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class HumanAction:
    action: str
    amount: int | None = None


@dataclass(frozen=True)
class SessionResult:
    ok: bool
    public_state: dict
    actions_since_cursor: tuple[dict, ...]
    legal_actions: dict | None
    hand_finished: bool
    tournament_finished: bool
    next_hand_started: bool
    cursor: int
    error: dict | None = None

    def to_dict(self):
        data = asdict(self)
        data["actions_since_cursor"] = list(self.actions_since_cursor)
        return data


def parse_human_action(text):
    normalized = " ".join(text.strip().lower().replace("allin", "all in").split())
    if normalized in {"fold", "check", "call", "all in"}:
        return HumanAction("all_in" if normalized == "all in" else normalized)
    match = re.fullmatch(r"raise\s*(\d+)", normalized)
    if match:
        return HumanAction("raise", int(match.group(1)))
    if normalized == "raise":
        raise ValueError("raise amount is required")
    raise ValueError(f"unsupported poker action: {text}")
```

Construct all `SessionResult` instances through one helper so success and failure have the same keys. Failure results include the engine error plus current legal actions and leave the cursor unchanged.

- [ ] **Step 4: Run parser and full regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestHumanActionParsing`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_session.py skills/texas-holdem-poker/scripts/test_poker_session.py
git commit -m "feat: define poker session action contract"
```

### Task 2: Execute an atomic human-to-human-turn loop with complete event packets

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_session.py`
- Modify: `skills/texas-holdem-poker/scripts/test_poker_session.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`

- [ ] **Step 1: Add failing intervening-action and cursor tests**

```python
# append to test_poker_session.py
from poker_engine import PokerEngine
from poker_session import PokerSession


class TestSessionLoop(unittest.TestCase):
    def test_packet_contains_every_intervening_action_once(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=121, dealer_button=0)
        session = PokerSession(engine, viewer="You")
        result = session.act("call", cursor=0)
        ids = [event["event_id"] for event in result.actions_since_cursor]
        self.assertEqual(ids, list(range(1, result.cursor + 1)))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(result.hand_finished or result.public_state["current_player_name"] == "You")

        repeated = session.show(cursor=result.cursor)
        self.assertEqual(repeated.actions_since_cursor, ())

    def test_rejected_human_action_does_not_run_npcs(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob"], rng_seed=122, dealer_button=0)
        session = PokerSession(engine, viewer="You")
        before = len(engine.state["event_log"])
        result = session.act("raise 1", cursor=before)
        self.assertEqual(result.ok, False)
        self.assertEqual(len(engine.state["event_log"]), before)
        self.assertEqual(result.cursor, before)
```

- [ ] **Step 2: Run loop tests and confirm absent orchestration**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionLoop`

Expected: missing `PokerSession` or loop behavior.

- [ ] **Step 3: Implement the session loop using public/private boundaries**

```python
# poker_session.py
class PokerSession:
    def __init__(self, engine, viewer="You"):
        self.engine = engine
        self.viewer = viewer

    def act(self, text, cursor=0):
        human_action = parse_human_action(text)
        result = self.engine.try_action(self.viewer, human_action.action, human_action.amount or 0)
        if not result["ok"]:
            return self.failure_result(result, cursor)
        return self.run_until_human_or_end(cursor)

    def run_until_human_or_end(self, cursor):
        guard = 0
        while not self.engine.hand_finished() and self.engine.get_current_player_name() != self.viewer:
            guard += 1
            if guard > 500:
                raise RuntimeError("session exceeded 500 actions in one hand")
            npc_name = self.engine.get_current_player_name()
            observation = self.engine.npc_observation(npc_name)
            decision = self.engine.choose_npc_action(npc_name, observation)
            expected_counter = self.engine.state["strategy_rng_counter"]
            accepted = self.engine.try_npc_action(npc_name, decision, expected_counter)
            if not accepted["ok"]:
                raise RuntimeError(f"strategy selected illegal action: {accepted['error']}")
        if self.engine.hand_finished():
            return self.finish_packet_and_maybe_deal(cursor)
        return self.build_result(cursor)
```

`build_result` must select events with `event_id > cursor`, assert ids are strictly ascending, project state through `player_view`, expose legal human actions only when the human is the current actor, and return the latest public event id as the cursor. Do not build output from `last_action_desc`.

- [ ] **Step 4: Run loop, privacy, and full tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionLoop test_state_views`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_session.py skills/texas-holdem-poker/scripts/test_poker_session.py skills/texas-holdem-poker/scripts/poker_engine.py
git commit -m "feat: run complete poker session turns"
```

### Task 3: Continue after human folds and auto-deal with hand-end snapshots

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_session.py`
- Modify: `skills/texas-holdem-poker/scripts/test_poker_session.py`

- [ ] **Step 1: Add failing fold-continuation and auto-next tests**

```python
# append to test_poker_session.py
def configure_finished_state(engine, *, hand_count, tournament_finished):
    engine.init_game(["You", "Alice", "Bob"], rng_seed=130, dealer_button=0)
    engine.state.update(
        hand_count=hand_count, round="finished", current_player=-1,
        finish_reason="all_others_folded", tournament_finished=tournament_finished,
    )
    engine.state["event_log"].append({
        "event_id": 1, "hand_count": hand_count, "type": "hand_finished",
        "finish_reason": "all_others_folded",
        "end_stacks": {p["name"]: p["chips"] for p in engine.state["players"]},
    })


class TestSessionPreferences(unittest.TestCase):
    def test_human_fold_still_returns_rest_of_public_hand(self):
        engine = PokerEngine()
        engine.init_game(["You", "Alice", "Bob", "Casey"], rng_seed=131, dealer_button=1)
        session = PokerSession(engine, viewer="You")
        result = session.act("fold", cursor=0)
        self.assertTrue(any(event["player"] != "You" for event in result.actions_since_cursor))
        self.assertTrue(any(event["type"] == "hand_finished" for event in result.actions_since_cursor))
        self.assertIn("end_stacks", next(event for event in result.actions_since_cursor if event["type"] == "hand_finished"))

    def test_default_auto_next_deals_without_confirmation(self):
        engine = PokerEngine()
        configure_finished_state(engine, tournament_finished=False, hand_count=7)
        session = PokerSession(engine, viewer="You")
        result = session.finish_packet_and_maybe_deal(cursor=0)
        self.assertEqual(result.next_hand_started, True)
        self.assertEqual(result.public_state["hand_count"], 8)
        self.assertEqual(result.public_state["round"], "preflop")

    def test_disabled_auto_next_keeps_finished_hand_visible(self):
        engine = PokerEngine()
        configure_finished_state(engine, tournament_finished=False, hand_count=7)
        engine.state["session_preferences"]["auto_next_hand"] = False
        result = PokerSession(engine).finish_packet_and_maybe_deal(cursor=0)
        self.assertEqual(result.next_hand_started, False)
        self.assertEqual(result.public_state["round"], "finished")
```

- [ ] **Step 2: Run preference tests and confirm early-return behavior**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionPreferences`

Expected: fold returns before the hand ends, hand-end stacks are missing, or next hand is not dealt.

- [ ] **Step 3: Implement fold continuation and two-snapshot auto-next packets**

```python
# poker_session.py
def finish_packet_and_maybe_deal(self, cursor):
    finished_view = player_view(self.engine.state, self.viewer)
    finished_events = self.events_after(cursor)
    if self.engine.tournament_finished() or not self.engine.session_preference("auto_next_hand"):
        return self.build_result(cursor, public_state=finished_view, events=finished_events)
    self.engine.start_next_hand()
    dealt_view = player_view(self.engine.state, self.viewer)
    return self.build_result(
        cursor,
        public_state=dealt_view,
        events=self.events_after(cursor),
        hand_finished=True,
        next_hand_started=True,
    )
```

The hand-finished, showdown, payout, and end-stack events remain in `actions_since_cursor` while `public_state` points to the new deal, so no extra private snapshot is needed. The fold path must keep the NPC loop running until `hand_finished`, regardless of whose turn would otherwise be returned. When the human has zero chips, set tournament status instead of auto-dealing.

- [ ] **Step 4: Run preference, archive, and regression tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionPreferences test_engine_history.TestEngineHardening.test_start_next_hand_archives_final_showdown_first`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_session.py skills/texas-holdem-poker/scripts/test_poker_session.py
git commit -m "feat: continue folded hands and auto-deal"
```

### Task 4: Render complete public action, showdown, payout, and stack information

**Files:**
- Create: `skills/texas-holdem-poker/scripts/session_render.py`
- Modify: `skills/texas-holdem-poker/scripts/test_poker_session.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_session.py`

- [ ] **Step 1: Add failing rendering tests for previously missed information**

```python
# append to test_poker_session.py
from session_render import render_session_result


class TestSessionRendering(unittest.TestCase):
    def test_renderer_shows_every_action_in_order(self):
        result = make_session_result(actions_since_cursor=(
            {"event_id": 8, "type": "action", "player": "Casey", "action": "call", "amount_added": 50},
            {"event_id": 9, "type": "action", "player": "Robin", "action": "all_in_raise", "amount_added": 260, "street_total": 260},
            {"event_id": 10, "type": "street", "street": "flop", "cards": ["As", "7d", "2c"]},
        ))
        rendered = render_session_result(result)
        self.assertLess(rendered.index("Casey"), rendered.index("Robin"))
        self.assertLess(rendered.index("Robin"), rendered.index("Flop"))

    def test_showdown_names_cards_rank_payout_investment_and_net(self):
        result = make_session_result(actions_since_cursor=({
            "event_id": 11, "type": "showdown_player", "player": "Robin",
            "hole_cards": ["Kh", "Qh"], "hand_rank_name": "Two Pair",
            "gross_payout": 620, "invested": 300,
            "uncalled_return": 0, "net_result": 320,
        },))
        rendered = render_session_result(result)
        for expected in ("Robin", "Kh Qh", "Two Pair", "620", "300", "+320"):
            self.assertIn(expected, rendered)

    def test_hand_end_lists_every_players_stack(self):
        result = make_session_result(actions_since_cursor=({
            "event_id": 12, "type": "hand_finished",
            "end_stacks": {"You": 1280, "Casey": 740, "Robin": 980},
        },))
        rendered = render_session_result(result)
        for name in ("You", "Casey", "Robin"):
            self.assertIn(name, rendered)
```

- [ ] **Step 2: Run render tests and confirm missing module**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionRendering`

Expected: import error for `session_render`.

- [ ] **Step 3: Implement deterministic event-by-event rendering**

```python
# session_render.py
ACTION_LABELS = {
    "fold": "folds",
    "check": "checks",
    "call": "calls",
    "raise": "raises to",
    "all_in_call": "calls all-in",
    "all_in_raise_short": "raises all-in to",
    "all_in_raise": "raises all-in to",
}

def render_action(event):
    label = ACTION_LABELS[event["action"]]
    target = f" {event['street_total']}" if event["action"] in {"raise", "all_in_raise_short", "all_in_raise"} else ""
    return f"#{event['event_id']} {event['player']} {label}{target}"

def render_session_result(result):
    lines = []
    for event in result.actions_since_cursor:
        lines.extend(render_event(event))
    lines.extend(render_completed_hand(result))
    lines.extend(render_current_state(result))
    return "\n".join(lines)
```

Use event-specific renderers for actions, streets, uncalled returns, showdown reveals, side-pot awards, hand finish/end stacks, elimination, tournament finish, and next deal. Show `pot_total` and current legal actions when the human must act. Preserve event order and never infer a missing action from state deltas. A fold-ended hand must not render any opponent cards.

- [ ] **Step 4: Run renderer and privacy tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_poker_session.TestSessionRendering test_state_views`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/scripts/session_render.py skills/texas-holdem-poker/scripts/test_poker_session.py skills/texas-holdem-poker/scripts/poker_session.py
git commit -m "feat: render complete poker session packets"
```

### Task 5: Add session CLI, replay, and tournament end-to-end tests

**Files:**
- Modify: `skills/texas-holdem-poker/scripts/poker_session.py`
- Create: `skills/texas-holdem-poker/scripts/test_session_e2e.py`
- Modify: `skills/texas-holdem-poker/scripts/poker_engine.py`

- [ ] **Step 1: Write failing subprocess and replay tests**

```python
# test_session_e2e.py
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("poker_session.py")


class TestSessionCLI(unittest.TestCase):
    def run_cli(self, state_file, *args):
        env = {**os.environ, "POKER_STATE_FILE": str(state_file)}
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), *args], env=env,
            text=True, capture_output=True, check=False,
        )
        return completed, json.loads(completed.stdout)

    def test_init_and_action_emit_player_safe_json(self):
        with tempfile.TemporaryDirectory() as directory:
            state_file = Path(directory) / "game.json"
            init, first = self.run_cli(state_file, "init", "--players", "You,Alice,Bob", "--seed", "141")
            self.assertEqual(init.returncode, 0)
            actor = first["public_state"]["current_player_name"]
            if actor == "You":
                action, packet = self.run_cli(state_file, "act", "--input", "call", "--cursor", "0")
                self.assertEqual(action.returncode, 0)
                self.assertEqual(packet["ok"], True)
            self.assertNotIn("profile", json.dumps(first))

    def test_same_seed_and_action_script_replays_byte_identically(self):
        first = run_scripted_game(seed=142, actions=SCRIPTED_ACTIONS)
        second = run_scripted_game(seed=142, actions=SCRIPTED_ACTIONS)
        self.assertEqual(first, second)
```

- [ ] **Step 2: Run E2E tests and confirm missing CLI commands**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_session_e2e.TestSessionCLI`

Expected: CLI usage or subcommand failure.

- [ ] **Step 3: Implement stable JSON CLI and engine-owned deterministic state**

```python
# poker_session.py
def build_parser():
    import argparse
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    init = subparsers.add_parser("init")
    init.add_argument("--players", required=True)
    init.add_argument("--seed", type=int, required=True)
    act = subparsers.add_parser("act")
    act.add_argument("--input", required=True)
    act.add_argument("--cursor", type=int, default=0)
    show = subparsers.add_parser("show")
    show.add_argument("--cursor", type=int, default=0)
    return parser
```

Read `POKER_STATE_FILE` through `PokerEngine(state_file=...)`. Emit exactly one JSON object to stdout; diagnostics go to stderr. `init` creates a game and immediately runs NPCs until the human acts. `act` loads state, applies input, saves each accepted engine transition atomically, and emits a `SessionResult`. `show` is read-only and does not advance the game.

Add fixed-seed scripted replay helpers in the test module. Compare normalized event logs, community cards, payouts, end stacks, profile generation, and decision sequence. Do not compare OS-specific temporary paths or timestamps.

- [ ] **Step 4: Add 5–8 player tournament smoke coverage**

```python
# append to test_session_e2e.py
class TestTournamentSmoke(unittest.TestCase):
    def test_seeded_tournaments_finish_without_stall_or_chip_loss(self):
        for player_count in range(5, 9):
            result = run_autonomous_tournament(player_count=player_count, seed=500 + player_count)
            self.assertLess(result["action_count"], 100_000)
            self.assertEqual(result["final_chip_total"], player_count * 1000)
            self.assertEqual(result["remaining_players"], 1)
            self.assertEqual(result["invariant_failures"], [])
```

The autonomous test driver must select a legal deterministic policy for the human seat rather than bypassing session logic. Record any failure with seed, hand count, event cursor, and state path for direct replay.

- [ ] **Step 5: Run E2E, tournament, and full suites**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_session_e2e`

Expected: all replay and 5–8 player tournament tests pass.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add skills/texas-holdem-poker/scripts/poker_session.py skills/texas-holdem-poker/scripts/test_session_e2e.py skills/texas-holdem-poker/scripts/poker_engine.py
git commit -m "test: add replayable poker session e2e coverage"
```

### Task 6: Update the skill and README to use the session layer

**Files:**
- Modify: `skills/texas-holdem-poker/SKILL.md`
- Modify: `README.md`

- [ ] **Step 1: Add a failing documentation contract test**

```python
# append to test_session_e2e.py
class TestSkillContract(unittest.TestCase):
    def test_skill_routes_gameplay_through_session_and_states_visibility_rules(self):
        skill = Path(__file__).parents[1].joinpath("SKILL.md").read_text(encoding="utf-8")
        self.assertIn("poker_session.py", skill)
        self.assertNotIn("Decide NPC actions yourself", skill)
        for phrase in (
            "all public actions", "after the user folds", "showdown",
            "all surviving player stacks", "automatically start the next hand",
        ):
            self.assertIn(phrase, skill)
```

- [ ] **Step 2: Run the contract test and confirm old instructions fail**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_session_e2e.TestSkillContract`

Expected: one or more required session/visibility phrases are absent.

- [ ] **Step 3: Rewrite gameplay instructions around the session JSON contract**

Document exact commands:

```bash
python3 scripts/poker_session.py init --players You,Alice,Bob,Casey,Robin,Morgan --seed 20260827
python3 scripts/poker_session.py act --input "raise 100" --cursor 12
python3 scripts/poker_session.py show --cursor 18
```

Require the skill to retain the returned cursor, render `actions_since_cursor` in order, show the completed-hand snapshot before the auto-dealt hand, display all surviving stacks at hand end, and ask only for a human action when `legal_actions` is non-null. State that the skill must continue after user fold, may reveal non-folded showdown hands only, and must never inspect the raw state file or private/debug view for narration.

Update `README.md` with V2 component boundaries, action amount semantics, environment/state-file usage, fixed-seed replay, full test command, statistical simulation command, and a clear note that the project is for play simulation rather than real-money gambling. Keep the upstream-license caveat from the approved design.

- [ ] **Step 4: Run documentation contract and full tests**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest test_session_e2e.TestSkillContract`

Expected: `OK`.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add skills/texas-holdem-poker/SKILL.md README.md skills/texas-holdem-poker/scripts/test_session_e2e.py
git commit -m "docs: route poker skill through session engine"
```

### Task 7: Perform the 6-player 50-hand human playtest gate

**Files:**
- Create: `docs/playtests/2026-08-27-v2-playtest.md`
- Modify only if evidence requires: `skills/texas-holdem-poker/scripts/npc_profiles.py`
- Modify only if evidence requires: `skills/texas-holdem-poker/scripts/npc_strategy.py`

- [ ] **Step 1: Create the playtest log before playing**

```markdown
# Poker Skill V2 Human Playtest

- Date:
- Commit:
- Seed:
- Players: You + 5 NPCs
- Starting chips: 1000 each
- Required hands: 50 minimum

## Per-hand audit

| Hand | Hero action path | Missed public action? | Street advanced early? | Showdown visibility correct? | End stacks shown? | Notes |
|---:|---|---|---|---|---|---|

## Behavior observations by NPC

| NPC | Preflop initiative observed | Delayed strong action observed | Marginal/draw pressure observed | Predictability concern |
|---|---|---|---|---|

## Acceptance

- [ ] No missing public action.
- [ ] No premature street.
- [ ] Every hand-end stack list reconciles to 6000 chips.
- [ ] Fold-ended hands reveal no hidden cards.
- [ ] Showdown reports cards, rank, gross payout, invested chips, returns, and net result.
- [ ] NPCs show persistent differences across the session.
- [ ] A single large postflop bet is not a reliable top-pair-or-better signal.
```

- [ ] **Step 2: Run the full automated baseline before human play**

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'`

Expected: all tests pass.

Run: `PYTHONPATH=skills/texas-holdem-poker/scripts python3 skills/texas-holdem-poker/scripts/simulate_strategy.py --decisions 10000 --seed 20260827`

Expected: the committed statistical acceptance report passes before subjective review.

- [ ] **Step 3: Play at least 50 hands and fill every audit row**

Start a six-player session with 1000 chips each and one recorded seed. Do not inspect profiles or private traces while playing. After every hand, reconcile displayed stacks to 6000 total chips and record any missing action, visibility issue, order error, or confusing payout. Track behavioral impressions by NPC across multiple hands rather than inferring style from one hand.

- [ ] **Step 4: Convert every correctness finding into a failing automated test first**

For any rule, audit, leak, or replay defect, add the smallest failing regression test to the owning test module, run it to reproduce the defect, implement the fix, run the full suite, and record the regression test name in the playtest log.

For subjective behavior concerns, tune only named profile centers or strategy coefficients, rerun the 10,000-decision report, and continue the same playtest only if the statistical acceptance ranges still pass.

- [ ] **Step 5: Record the final human verdict and commit evidence**

The verdict must be one of `accepted`, `accepted with documented tuning`, or `not accepted`. `Not accepted` keeps the implementation branch open and lists concrete next experiments; automated green tests alone cannot override it.

```bash
git add docs/playtests/2026-08-27-v2-playtest.md
git commit -m "test: record poker skill v2 human playtest"
```

## Plan Verification

- [ ] Run `git diff --check` and resolve every whitespace error.
- [ ] Run `rg -n "TODO|TBD|FIXME|XXX|implement later|similar to" skills/texas-holdem-poker docs/playtests` and resolve every hit introduced by this plan.
- [ ] Confirm the session packet shows every event after the prior cursor exactly once.
- [ ] Confirm a human fold still produces the rest of the hand, hand-end stacks, and—when enabled—the next deal in one response.
- [ ] Confirm same-seed scripted replay matches all public actions, boards, showdowns, payouts, and stacks.
- [ ] Confirm 5-, 6-, 7-, and 8-player tournament smoke tests finish without stalls or chip loss.
- [ ] Confirm the skill never reads raw/private/debug state for player narration.
- [ ] Do not mark V2 complete until the filled 50-hand human playtest verdict is accepted.
