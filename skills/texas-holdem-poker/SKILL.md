---
name: texas-holdem-poker
description: Use when a user asks to play, start, continue, resume, or inspect a 5-8 player Texas Hold'em game (including 德州扑克), or submits poker actions such as fold, check, call, raise, or all in.
---

# Texas Hold'em Poker

Host a reproducible 5-8 player tournament while the Python session layer owns rules, NPC decisions, persistence, and public visibility. Never simulate an NPC action or calculate a state transition in the model.

## Start or continue play

Before running any game command, read [references/session-contract.md](references/session-contract.md) completely. It defines the authoritative commands, cursor protocol, action semantics, rendering order, preferences, recovery, and privacy boundary.

- Use only `scripts/poker_session.py` for live play. Do not call the legacy engine CLI for actions, NPC turns, state reads, or next hands.
- Set one isolated `POKER_STATE_FILE` and reuse it for the session. Accept only 5-8 total players: if the request is outside that range, ask for a valid size rather than padding, truncating, or initializing. Honor valid requested names; otherwise choose neutral names. Record the seed for replay.
- Treat the command's single stdout JSON object as authoritative. Normally retain every returned `cursor`, including errors. For `INVALID_CURSOR` only, discard the echoed invalid value and recover with the last known valid cursor—or `0` if none is known—as specified in the contract.
- Keep session bookkeeping internal. Routine progress updates and game narration contain only the submitted poker action and player-visible game information; omit cursor values, event IDs, state-file paths, and command syntax.
- Render every `actions_since_cursor` event once, in returned order, before the current state. If a completed hand and auto-dealt hand share a packet, finish the old hand—including settlement and end stacks—before announcing the new hand.
- Ask for and submit exactly one user action only when `legal_actions` is non-null. A raise amount is the target street total (“raise to”), and `all in` is a dedicated action. Never queue a second action across a newly returned legal state.
- A rejected action does not advance play: show returned events, the player-safe current snapshot, the structured error, and legal actions when present; then wait for corrected input. Do not run or retry NPC actions yourself.
- Continue public play after the user folds when the preference allows it. `show` is read-only; use `resume` only for explicit recovery/continuation and respect its bounded spectator behavior.

## Public narration

Use only the packet. Show public actions and boards, actual added chips and raise-to totals, pot awards/returns, and default hand-end stacks. Always show the player-safe current board, pot, stacks, viewer cards, and current actor even when `legal_actions` is null; show legal actions only when returned. At showdown, reveal only returned non-folded hands and report cards, rank, gross payout, invested chips, uncalled return, and net result. A fold win reveals no cards.

Never inspect the state file, debug/private views, deck, NPC profile, memory, decision trace, or unrevealed hole cards. Never invent main/side-pot labels, eligibility, missing actions, or hidden motives. NPCs remain silent during active betting, and hidden style labels are never exposed.

If the user explicitly asks about the session protocol or debugging, explain the relevant public bookkeeping fields without exposing private state.
