import copy

from poker_engine import PUBLIC_EVENT_FIELDS, legal_actions_for_state
from npc_strategy import LegalActions, NPCObservation


PUBLIC_PLAYER_FIELDS = (
    "name",
    "chips",
    "current_bet",
    "folded",
    "all_in",
    "eliminated",
    "last_action",
)

PUBLIC_STATE_FIELDS = (
    "schema_version",
    "game_id",
    "hand_count",
    "round",
    "current_round_highest_bet",
    "dealer_button",
    "small_blind_index",
    "big_blind_index",
    "last_action_desc",
    "tournament_finished",
    "tournament_winner",
)

PUBLIC_SETTLEMENT_FIELDS = (
    "finish_reason",
    "winners",
    "gross_payouts",
    "invested",
    "uncalled_returns",
    "net_results",
)

PUBLIC_EVENT_BASE_FIELDS = ("event_id", "type", "hand_count")

PUBLIC_SHOWDOWN_FIELDS = (
    "name",
    "hole_cards",
    "hand_rank_name",
    "won_chips",
    "score_repr",
)


def _project_fields(source, fields):
    return {
        field: copy.deepcopy(source[field])
        for field in fields
        if field in source
    }


def _player_by_name(state, player_name):
    for player in state.get("players", []):
        if player.get("name") == player_name:
            return player
    raise ValueError(f"Unknown player: {player_name}")


def _current_player_name(state):
    index = state.get("current_player", -1)
    players = state.get("players", [])
    if isinstance(index, int) and 0 <= index < len(players):
        return players[index].get("name")
    return None


def _public_events(state):
    events = []
    for event in state.get("event_log", []):
        event_type = event.get("type")
        allowed_fields = PUBLIC_EVENT_BASE_FIELDS + tuple(
            PUBLIC_EVENT_FIELDS.get(event_type, ())
        )
        events.append(_project_fields(event, allowed_fields))
    return events


def public_events_for_hand(state, hand_count):
    """Return a detached, allow-listed event slice for one completed hand."""
    return [
        event for event in _public_events(state)
        if event.get("hand_count") == hand_count
    ]


def _guarded_showdown_results(state):
    if (
        state.get("finish_reason") != "showdown"
        or state.get("round") not in ("finished", "showdown")
        or state.get("current_player") != -1
    ):
        return []

    eligible_showdown_players = {
        player.get("name") for player in state.get("players", [])
        if not player.get("folded", False)
    }
    results = []
    projected_names = set()
    for row in state.get("showdown_snapshot", []):
        name = row.get("name")
        if name not in eligible_showdown_players or name in projected_names:
            continue
        results.append(_project_fields(row, PUBLIC_SHOWDOWN_FIELDS))
        projected_names.add(name)
    return results


def public_view(state):
    view = _project_fields(state, PUBLIC_STATE_FIELDS)
    view.update(
        community_cards=copy.deepcopy(state.get("community_cards", [])),
        pot_total=state.get("pot", 0)
        + sum(player.get("current_bet", 0) for player in state.get("players", [])),
        current_player_name=_current_player_name(state),
        players=[
            _project_fields(player, PUBLIC_PLAYER_FIELDS)
            for player in state.get("players", [])
        ],
        events=_public_events(state),
    )
    view.update(_project_fields(state, PUBLIC_SETTLEMENT_FIELDS))

    showdown_results = _guarded_showdown_results(state)
    if showdown_results:
        view["showdown_results"] = showdown_results
        shown_cards = {
            row["name"]: row["hole_cards"]
            for row in showdown_results
            if "name" in row and "hole_cards" in row
        }
        for player in view["players"]:
            if player.get("name") in shown_cards:
                player["hole_cards"] = copy.deepcopy(shown_cards[player["name"]])

    return view


def player_view(state, viewer):
    own_player = _player_by_name(state, viewer)
    view = public_view(state)
    public_player = next(
        player for player in view["players"] if player.get("name") == viewer
    )
    public_player["hole_cards"] = copy.deepcopy(own_player.get("hole_cards", []))
    view["legal_actions"] = (
        legal_actions_for_state(state, viewer)
        if _current_player_name(state) == viewer
        else None
    )
    return view


def npc_view(state, npc_name):
    npc = _player_by_name(state, npc_name)
    view = public_view(state)
    view["players_by_name"] = {
        player["name"]: copy.deepcopy(player) for player in view["players"]
    }
    view["private"] = {
        "hole_cards": copy.deepcopy(npc.get("hole_cards", [])),
        "profile": copy.deepcopy(npc.get("profile", {})),
        "memory": copy.deepcopy(npc.get("memory", {})),
        "legal_actions": (
            legal_actions_for_state(state, npc_name)
            if _current_player_name(state) == npc_name
            else None
        ),
    }
    return view


_RANK_VALUES = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}


def _clamp_unit(value):
    return max(0.0, min(1.0, value))


def _card_rank(card):
    return _RANK_VALUES[card[:-1]]


def _visible_hand_features(hole_cards, community_cards):
    """Derive coarse strength/draw features from exactly the visible cards."""
    cards = tuple(hole_cards) + tuple(community_cards)
    ranks = [_card_rank(card) for card in cards]
    suits = [card[-1] for card in cards]
    rank_counts = {rank: ranks.count(rank) for rank in set(ranks)}
    pair_bonus = 0.22 if max(rank_counts.values(), default=0) >= 2 else 0.0
    trips_bonus = 0.16 if max(rank_counts.values(), default=0) >= 3 else 0.0
    rank_value = (sum(_card_rank(card) for card in hole_cards) / max(len(hole_cards), 1) - 2) / 12
    suited_bonus = 0.06 if len(hole_cards) == 2 and hole_cards[0][-1] == hole_cards[1][-1] else 0.0
    connected_bonus = (
        0.06 if len(hole_cards) == 2 and abs(_card_rank(hole_cards[0]) - _card_rank(hole_cards[1])) <= 2
        else 0.0
    )
    made_bonus = min(0.34, (len(community_cards) / 5) * (pair_bonus + trips_bonus))
    hand_strength = _clamp_unit(0.12 + 0.52 * rank_value + pair_bonus + made_bonus + suited_bonus + connected_bonus)

    suit_draw = max((suits.count(suit) for suit in set(suits)), default=0) >= 4
    unique_ranks = sorted(set(ranks))
    straight_draw = any(
        len([rank for rank in unique_ranks if low <= rank <= low + 4]) >= 4
        for low in range(2, 11)
    ) or {14, 2, 3, 4}.issubset(set(unique_ranks))
    draw_strength = 0.0
    if suit_draw:
        draw_strength += 0.55
    if straight_draw:
        draw_strength += 0.45
    return hand_strength, _clamp_unit(draw_strength)


def _position_for_player(state, player_name):
    players = state.get("players", [])
    live_indices = [
        index for index, player in enumerate(players)
        if not player.get("eliminated", False)
    ]
    player_index = next(
        index for index in live_indices if players[index].get("name") == player_name
    )
    if not live_indices:
        raise ValueError("cannot assign a position without a live seat")

    button = state.get("dealer_button", 0)
    if button not in live_indices:
        for offset in range(1, len(players) + 1):
            candidate = (button + offset) % len(players)
            if candidate in live_indices:
                button = candidate
                break
    ordered_ring = [
        live_indices[(live_indices.index(button) + offset) % len(live_indices)]
        for offset in range(len(live_indices))
    ]
    if player_index == ordered_ring[0]:
        return "button"
    if len(ordered_ring) == 2:
        return "big_blind"
    if player_index == ordered_ring[1]:
        return "small_blind"
    if player_index == ordered_ring[2]:
        return "big_blind"

    late_positions = ordered_ring[3:]
    if len(late_positions) == 1 or player_index == late_positions[0]:
        return "utg"
    if player_index == late_positions[-1]:
        return "cutoff"
    return "middle"


def _effective_stack(public_players, actor):
    actor_stack = actor.get("chips", 0)
    opponent_stacks = [
        player.get("chips", 0)
        for player in public_players
        if player.get("name") != actor.get("name")
        and not player.get("folded", False)
        and not player.get("eliminated", False)
    ]
    return min(actor_stack, max(opponent_stacks, default=actor_stack))


def _is_raise_action(action):
    return action in {"raise", "all_in_raise", "all_in_raise_short"}


def _latest_aggressive_actor(action_events):
    """Return the owner of the most recent initiative-changing action."""
    for event in reversed(action_events):
        if _is_raise_action(event.get("action")):
            return event.get("player")
    return None


def npc_observation(state, npc_name, legal_actions):
    """Build the exact privacy-safe decision input for one NPC.

    The state is inspected only through the public projection plus the actor's
    own private cards.  The returned observation never contains profiles,
    memory, decision traces, deck order, or any opponent's hole cards.
    """
    view = npc_view(state, npc_name)
    actor = next(player for player in view["players"] if player.get("name") == npc_name)
    public_players = tuple(
        _project_fields(player, PUBLIC_PLAYER_FIELDS)
        for player in view["players"]
    )
    current_events = tuple(public_events_for_hand(state, view.get("hand_count")))
    own_cards = tuple(view["private"]["hole_cards"])
    if len(own_cards) != 2:
        raise ValueError("an NPC observation requires exactly two actor hole cards")
    hand_strength, draw_strength = _visible_hand_features(
        own_cards, tuple(view.get("community_cards", []))
    )
    action_events = [event for event in current_events if event.get("type") == "action"]
    initiative_actor = _latest_aggressive_actor(action_events)
    return NPCObservation(
        actor=npc_name,
        hole_cards=own_cards,
        community_cards=tuple(view.get("community_cards", [])),
        street=view.get("round", "preflop"),
        position=_position_for_player(state, npc_name),
        public_players=public_players,
        public_events=current_events,
        stack=actor.get("chips", 0),
        effective_stack=_effective_stack(public_players, actor),
        big_blind=10,
        hand_strength=hand_strength,
        draw_strength=draw_strength,
        had_initiative=initiative_actor == npc_name,
        prior_raise_count=sum(
            _is_raise_action(event.get("action")) for event in action_events
        ),
        legal=LegalActions(
            actions=tuple(legal_actions.get("actions", ())),
            to_call=legal_actions.get("to_call", 0),
            min_raise_to=legal_actions.get("min_raise_to"),
            max_raise_to=legal_actions.get("max_raise_to", 0),
            pot_total=view.get("pot_total", 0),
        ),
    )


def debug_view(state):
    return copy.deepcopy(state)
