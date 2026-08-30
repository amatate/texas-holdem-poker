# Poker session contract

Read this complete reference before running a live game. Run commands from the `skills/texas-holdem-poker` directory, or adjust the script path without changing the command contract.

## State and commands

Choose one isolated state path and pass it on every command:

```bash
POKER_STATE_FILE=/absolute/path/session.json python3 scripts/poker_session.py init --players "You,Alice,Bob,Casey,Robin,Morgan" --seed 20260827
POKER_STATE_FILE=/absolute/path/session.json python3 scripts/poker_session.py act --input "raise 100" --cursor 12
POKER_STATE_FILE=/absolute/path/session.json python3 scripts/poker_session.py show --cursor 18
POKER_STATE_FILE=/absolute/path/session.json python3 scripts/poker_session.py resume --cursor 18
POKER_STATE_FILE=/absolute/path/session.json python3 scripts/poker_session.py configure --auto-next-hand false --cursor 25
```

`init` accepts only 5-8 unique players with `You` exactly once and an integer seed. A request outside that range is a structured `CLI_USAGE` failure and must not create or replace the state file. Ask the user for a valid size; do not silently add or remove seats. A valid init deals and runs NPCs until the user acts or a bounded hand/tournament end. The session layer assigns and persists hidden NPC preferences.

`act` accepts one of `fold`, `check`, `call`, `raise N`, or `all in`. `N` is the target total for the current street, not chips added. Use only actions and raise bounds in the latest non-null `legal_actions`. If one message contains multiple future actions, submit only the currently applicable first action; do not consume another until a new packet confirms its legality.

`show` never advances state or RNG. `resume` explicitly advances an interrupted NPC turn or at most one spectator hand when `You` is eliminated. Do not loop `resume` to tournament end unless the user explicitly asks to keep spectating.

`configure` accepts exact `true`/`false` values for:

- `--auto-next-hand`: automatically deal after a completed hand.
- `--continue-after-fold`: finish public action after `You` folds.
- `--show-stacks-after-hand`: render the archived hand-end stacks.

All three default to `true`. Configuration is read/write only; it does not advance play. If the user stops playing, do not issue another mutating command.

## JSON and cursor protocol

Each command writes exactly one JSON object to stdout. Diagnostics may appear on stderr; narration uses the JSON packet. Its stable fields are:

```text
ok, public_state, actions_since_cursor, legal_actions,
hand_finished, tournament_finished, next_hand_started, cursor, error
```

Pass the latest returned `cursor` to the next command and normally replace the saved cursor with every response's cursor, including failures. Render all `actions_since_cursor` events in listed order, once each. Event IDs are the audit order; do not reorder, collapse, or reconstruct them from the current table.

Cursor values, event IDs, state-file paths, and command syntax are internal session bookkeeping. Routine user-facing progress updates and game narration omit them and present only the submitted action plus player-visible game information. Explain bookkeeping fields only when the user explicitly asks about the protocol or debugging.

`INVALID_CURSOR` is the sole exception: its packet echoes the rejected input value, which is not a valid recovery cursor. Keep the last known valid cursor and run read-only `show` with it. If no valid cursor is known, run read-only `show --cursor 0` to rebuild the complete public audit, then retain that successful response's cursor. Never retry a mutating command merely to recover a cursor.

If `ok` is false, render returned events once, then the player-safe current snapshot, then `error.code`, `error.message`, and retryability. Legal actions appear only when returned. Do not automatically repeat a mutating command. Invalid/rejected user input neither advances NPCs nor changes the accepted action history.

Ask the user for an action only when `legal_actions` is an object. When it is null, do not invent a human turn. Normal `act` already runs intervening NPCs. Use `resume` only when explicit continuation/recovery is appropriate.

## Complete public rendering

Render each supported event using only its supplied fields:

- `action`: actor, action, actual `amount_added`, `street_total` (raise-to), `pot_total`, and `stack_after`.
- `street`: street, `community_cards`, and `pot_total`.
- `uncalled_return`: player, returned amount, stack, and remaining pot.
- `showdown_player`: returned hole cards, hand rank, `gross_payout`, `invested`, `uncalled_return`, and signed `net_result`.
- `pot_award`: player, amount, stack, and remaining pot.
- `hand_finished`: winners and every supplied `end_stacks` entry unless stack display is disabled.
- `elimination` and `tournament_finished`: the named player/winner.

Render unsupported public event types or versions as unsupported rather than dropping them or guessing their meaning.

When one packet completes a hand and starts another, preserve event order: old-hand actions, boards, showdown/awards/returns, result, end stacks, then the new-hand marker and new-hand actions/current state. Do not use the new current state to overwrite the completed-hand snapshot.

A showdown exposes only the non-folded hands returned in `showdown_player` events. A hand won by folds has no public opponent cards. Pot-award events do not contain pot eligibility or main/side labels; list the actual awards and returns without inventing those details.

After events, always render the current public board, pot, stacks, viewer cards, and player to act when supplied—even during an NPC turn, after elimination/finish, or on an error. Render legal actions only when present. Respect `show_stacks_after_hand=false` while preserving the immutable audit event.

## Privacy and authority boundary

The session JSON is the only live-play input. Never read `POKER_STATE_FILE` directly or call raw/private/debug state views. Never inspect or disclose the deck, RNG state, another live player's hole cards, hidden NPC profile, memory, decision trace, weights, or inferred style label.

Do not choose NPC actions, rerun a rejected NPC action, manually advance streets, calculate payouts, or call `poker_engine.py action/next_hand`. The legacy engine CLI is for compatibility/debugging outside player narration only.

The fixed seed plus player list, preference changes, and identical human action script reproduces the same session at the same code revision.
