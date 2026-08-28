# Texas Hold'em Poker Skill V2 / 德州扑克技能 V2

A reproducible 5-8 player Texas Hold'em tournament skill built on the [Agent Skills specification](https://agentskills.io). Rules, NPC choices, public narration, and private information have separate boundaries so actions and chip movement can be audited without exposing hidden strategy data.

这是一个基于 [Agent Skills 规范](https://agentskills.io) 的 5-8 人可重放德州扑克锦标赛技能。V2 将规则、NPC 决策、公开展示和私有信息分层，使每个动作与筹码变化可核对，同时不泄露隐藏策略数据。

## English

### What changed in V2

- `poker_engine.py` is the authoritative rules and settlement state machine: cards, betting order, legal actions, all-ins, side-pot settlement, events, and chip invariants.
- `npc_profiles.py`, `npc_memory.py`, and `npc_strategy.py` provide persistent hidden preferences, privacy-bounded adaptation, and seeded probabilistic decisions. A single bet is not a deterministic hand-strength label.
- `poker_session.py` is the only live-play command boundary. One user action is followed by every intervening NPC action and returned as one complete public JSON packet.
- `state_views.py` separates public, player, NPC, and debug projections. `session_render.py` renders only allow-listed public events.

The language model hosts the conversation and renders the public packet. It does not choose NPC moves, inspect their hidden cards/preferences, or calculate settlement.

### Install and requirements

The runtime uses Python 3 standard libraries only.

```bash
npx skills add amatate/texas-holdem-poker
```

Or copy `skills/texas-holdem-poker` into a compatible Agent Skills directory.

### Session CLI

Use a dedicated state file for each table:

```bash
export POKER_STATE_FILE=/absolute/path/poker-session.json

python3 skills/texas-holdem-poker/scripts/poker_session.py init \
  --players "You,Alice,Bob,Casey,Robin,Morgan" --seed 20260827

python3 skills/texas-holdem-poker/scripts/poker_session.py act \
  --input "raise 100" --cursor 12

python3 skills/texas-holdem-poker/scripts/poker_session.py show --cursor 18
python3 skills/texas-holdem-poker/scripts/poker_session.py resume --cursor 18

python3 skills/texas-holdem-poker/scripts/poker_session.py configure \
  --auto-next-hand false --continue-after-fold true \
  --show-stacks-after-hand true --cursor 18
```

Session `init` accepts 5-8 players with `You` exactly once. An invalid table size returns one structured `CLI_USAGE` JSON response without creating or replacing the state file.

`raise 100` means **raise to 100** for the current street. `all in` is a dedicated action. Each command emits one authoritative JSON object to stdout; retain the returned `cursor` and render every `actions_since_cursor` event once in order. `show` is read-only. `resume` is the explicit, bounded recovery/spectator command.

For an `INVALID_CURSOR` response only, do not adopt its echoed invalid cursor. Retry read-only `show` from the last known valid cursor, or from `0` when none is known, then retain the successful cursor. Current public board, pot, stacks, viewer cards, and actor remain renderable even when no legal user action exists or an error is returned.

The three preferences default to true: automatically deal the next hand, continue public play after the user folds, and show the archived stacks at every hand end.

For a fixed code revision, the same seed, player list, preference changes, and human action script reproduce the same public actions, boards, showdown, payouts, and stacks. Keep the state file for interruption recovery; do not edit it manually.

### Visibility and audit rules

- Before showdown, a player view includes only that player's hole cards.
- A fold-ended hand reveals no opponent hole cards.
- A real showdown reports returned non-folded cards, rank, gross payout, invested chips, uncalled return, and net result.
- Every public event has an ordered ID. The completed-hand snapshot is rendered before any auto-dealt next hand.
- Hidden NPC profiles, memory, weights, decision traces, RNG state, and deck order never enter player narration.
- Pot awards and returns are reported exactly as emitted. The renderer does not invent main/side-pot labels or eligibility that the public event does not contain.

The legacy `poker_engine.py` CLI remains available for compatibility and explicit debugging. It is not the Skill's gameplay path.

### Tests and replay checks

Run the complete suite:

```bash
PYTHONPATH=skills/texas-holdem-poker/scripts \
python3 -m unittest discover -s skills/texas-holdem-poker/scripts -p 'test_*.py'
```

Run session replay/tournament end-to-end tests:

```bash
PYTHONPATH=skills/texas-holdem-poker/scripts \
python3 -m unittest test_session_e2e
```

Run the statistical acceptance tests and generate a raw 10,000-decision report:

```bash
PYTHONPATH=skills/texas-holdem-poker/scripts \
python3 -m unittest test_strategy_statistics

PYTHONPATH=skills/texas-holdem-poker/scripts \
python3 skills/texas-holdem-poker/scripts/simulate_strategy.py \
  --decisions 10000 --seed 20260827
```

Test counts are intentionally not fixed here; use full discovery so new coverage is included.

## 中文

### V2 架构

- `poker_engine.py` 是规则与结算的权威状态机，负责发牌、行动顺序、合法动作、全押、分池结算、事件账本和筹码守恒。
- `npc_profiles.py`、`npc_memory.py`、`npc_strategy.py` 保存每个 NPC 的隐藏偏好，在仅使用可见信息的前提下做有限适应和带种子的概率决策。单次大额下注不再等同于确定牌力。
- `poker_session.py` 是唯一的实际对局入口。一次玩家动作及其后全部 NPC 动作会组成一个完整公开 JSON 包。
- `state_views.py` 隔离公开、玩家、NPC 与调试视图；`session_render.py` 只渲染白名单公开事件。

语言模型只负责理解玩家输入和展示公开包，不自行替 NPC 决策、不查看隐藏底牌/偏好，也不手算结算。

### 安装与环境

运行时只依赖 Python 3 标准库。

```bash
npx skills add amatate/texas-holdem-poker
```

也可以把 `skills/texas-holdem-poker` 复制到兼容 Agent Skills 的目录中。

### 会话命令

每张桌使用独立存档，并在所有命令中复用：

```bash
export POKER_STATE_FILE=/absolute/path/poker-session.json

python3 skills/texas-holdem-poker/scripts/poker_session.py init \
  --players "You,Alice,Bob,Casey,Robin,Morgan" --seed 20260827
python3 skills/texas-holdem-poker/scripts/poker_session.py act \
  --input "all in" --cursor 12
python3 skills/texas-holdem-poker/scripts/poker_session.py show --cursor 18
python3 skills/texas-holdem-poker/scripts/poker_session.py resume --cursor 18
python3 skills/texas-holdem-poker/scripts/poker_session.py configure \
  --auto-next-hand true --continue-after-fold true \
  --show-stacks-after-hand true --cursor 18
```

会话 `init` 只接受 5-8 人，且 `You` 必须恰好出现一次。人数越界时只返回一个结构化 `CLI_USAGE` JSON，不创建或覆盖存档。

`raise 100` 表示本街**加注到 100**，而不是再增加 100；`all in` 是独立动作。每条命令只在 stdout 输出一个权威 JSON；下一次调用必须带上最新 `cursor`，并按顺序、恰好一次展示全部 `actions_since_cursor`。`show` 只读，`resume` 仅用于显式、有限的恢复或旁观推进。

只有 `INVALID_CURSOR` 例外：不要采用错误包中原样回显的非法 cursor；应使用最后一个已知有效 cursor 执行只读 `show`，若没有则从 `0` 重建公开账本，再保存成功响应的 cursor。即使没有合法玩家动作或返回了错误，也应展示玩家可见的当前公共牌、底池、筹码、本人底牌和当前行动者。

三个偏好默认都是 `true`：一手结束后自动发下一手、玩家弃牌后继续展示公开过程、每手结束展示归档筹码。固定代码版本下，相同种子、玩家列表、偏好变化与玩家动作脚本可重放相同的公开过程。

### 隐私与展示

- 摊牌前只能看到自己的底牌；因全员弃牌而结束时不公开对手底牌。
- 真实摊牌展示返回的未弃牌底牌、牌型、总派彩、投入、无人跟注退回和净收益。
- 公开事件按 ID 排序；若同一个包还自动发了下一手，必须先完整展示上一手结算和每人筹码。
- NPC 隐藏偏好、记忆、决策权重/轨迹、随机状态与牌堆顺序永不进入玩家展示。
- 只按事件列出实际派彩与退回；公开数据没有主池/边池标签或资格时不得虚构。

旧版 `poker_engine.py` 命令行仅保留给兼容和显式调试，不是 Skill 的实际对局路径。测试、E2E 和统计命令与英文部分相同。

## Disclaimer / 免责声明

This project is for entertainment, software testing, and poker simulation only. It has no real-money ledger, payment, wagering, or cash-out capability and must not be used to facilitate real-money gambling. Strategy output is not financial or investment advice.

本项目仅用于娱乐、软件测试与扑克模拟，不提供真实货币账本、支付、下注或提现能力，不得用于协助任何真实货币赌博。策略输出不构成金融或投资建议。

## Upstream and license / 上游与许可证

This fork is based on [Alexzjt/texas-holdem-poker](https://github.com/Alexzjt/texas-holdem-poker). The approved V2 design did not find a clear upstream license file. A GitHub fork is suitable for this collaboration, but do not assume redistribution or commercial-use rights; confirm authorization with the upstream author before republishing, commercial use, merging upstream, or distributing derivatives.

本仓库 fork 自 [Alexzjt/texas-holdem-poker](https://github.com/Alexzjt/texas-holdem-poker)。V2 已批准设计中未发现明确的上游许可证文件。GitHub fork 可用于本次协作，但不得据此推定再发布或商业使用权；在对外发布、商业使用、向上游合并或分发衍生作品前，应先向上游作者确认授权。
