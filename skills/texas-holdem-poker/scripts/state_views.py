import copy

from poker_engine import (
    BIG_BLIND,
    CANONICAL_CARDS,
    InvalidStateError,
    PUBLIC_EVENT_FIELDS,
    evaluate_7_card_hand,
    legal_actions_for_state,
)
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
    "session_preferences",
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

PUBLIC_EVENT_BASE_FIELDS = (
    "event_id", "event_schema_version", "type", "hand_count",
)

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
    events = []
    for event in state.get("event_log", []):
        if event.get("hand_count") != hand_count:
            continue
        event_type = event.get("type")
        allowed_fields = PUBLIC_EVENT_BASE_FIELDS + tuple(
            PUBLIC_EVENT_FIELDS.get(event_type, ())
        )
        events.append(_project_fields(event, allowed_fields))
    return events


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
    view["viewer_name"] = viewer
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


def _straight_window_count(ranks):
    rank_set = set(ranks)
    windows = [set(range(low, low + 5)) for low in range(2, 11)]
    windows.append({14, 2, 3, 4, 5})
    return max((len(rank_set & window) for window in windows), default=0)


def _partial_hand_strength(hole_cards):
    """Stable preflop/partial-board heuristic when five cards are unavailable."""
    ranks = [_card_rank(card) for card in hole_cards]
    if not ranks:
        return 0.0
    average_rank = (sum(ranks) / len(ranks) - 2) / 12
    strength = 0.12 + 0.38 * average_rank
    if len(ranks) == 2:
        if ranks[0] == ranks[1]:
            strength += 0.18 + 0.08 * ((ranks[0] - 2) / 12)
        if hole_cards[0][-1] == hole_cards[1][-1]:
            strength += 0.05
        gap = abs(ranks[0] - ranks[1])
        if gap <= 1 or {ranks[0], ranks[1]} == {14, 2}:
            strength += 0.06
        elif gap == 2:
            strength += 0.03
        if min(ranks) >= 10:
            strength += 0.06
    return _clamp_unit(strength)


def visible_hand_features(hole_cards, community_cards):
    """Derive made-hand and live-draw features from visible cards only."""
    hole_cards = tuple(hole_cards)
    community_cards = tuple(community_cards)
    if len(hole_cards) != 2:
        raise InvalidStateError("visible hand features require exactly two hole cards")
    if len(community_cards) > 5:
        raise InvalidStateError("visible hand features allow at most five board cards")
    cards = hole_cards + community_cards
    if any(type(card) is not str or card not in CANONICAL_CARDS for card in cards):
        raise InvalidStateError("visible hand features received an invalid card")
    if len(cards) != len(set(cards)):
        raise InvalidStateError("visible hand features received duplicate cards")

    if len(cards) < 5:
        return _partial_hand_strength(hole_cards), 0.0

    rank_code, tie_breakers = evaluate_7_card_hand(
        list(hole_cards), list(community_cards)
    )
    category_bases = {
        0: 0.18,
        1: 0.40,
        2: 0.56,
        3: 0.70,
        4: 0.76,
        5: 0.82,
        6: 0.88,
        7: 0.94,
        8: 0.98,
    }
    primary_rank = tie_breakers[0] if tie_breakers else 2
    category_span = 0.04 if rank_code < 8 else 0.015
    hand_strength = _clamp_unit(
        category_bases[rank_code]
        + category_span * ((primary_rank - 2) / 12)
    )

    # A draw is live only while at least one community card remains. A made
    # straight/flush is not reported as a draw to the same category.
    if len(community_cards) >= 5:
        return hand_strength, 0.0
    ranks = [_card_rank(card) for card in cards]
    suits = [card[-1] for card in cards]
    made_flush = max((suits.count(suit) for suit in set(suits)), default=0) >= 5
    made_straight = _straight_window_count(ranks) >= 5
    flush_draw = (
        not made_flush
        and max((suits.count(suit) for suit in set(suits)), default=0) == 4
    )
    straight_draw = not made_straight and _straight_window_count(ranks) == 4
    draw_strength = (0.55 if flush_draw else 0.0) + (
        0.45 if straight_draw else 0.0
    )
    return hand_strength, _clamp_unit(draw_strength)


def _position_for_player(state, player_name):
    players = state.get("players", [])
    live_indices = [
        index for index, player in enumerate(players)
        if not player.get("eliminated", False)
    ]
    if not live_indices:
        raise InvalidStateError("cannot assign a position without a live seat")
    matching_indices = [
        index for index in live_indices
        if players[index].get("name") == player_name
    ]
    if len(matching_indices) != 1:
        raise InvalidStateError(f"{player_name} is not a live player")
    player_index = matching_indices[0]

    button = state.get("dealer_button", 0)
    if type(button) is not int:
        raise InvalidStateError("dealer button must be an integer seat")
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

    Every value is copied through an explicit public allow-list, except the
    actor's own cards. The returned observation never contains profiles,
    memory, decision traces, deck order, or any opponent's hole cards.
    """
    npc = _player_by_name(state, npc_name)
    public_players = tuple(
        _project_fields(player, PUBLIC_PLAYER_FIELDS)
        for player in state.get("players", [])
    )
    actor = next(
        player for player in public_players if player.get("name") == npc_name
    )
    hand_count = state.get("hand_count")
    current_events = tuple(public_events_for_hand(state, hand_count))
    own_cards = tuple(copy.deepcopy(npc.get("hole_cards", [])))
    if len(own_cards) != 2:
        raise ValueError("an NPC observation requires exactly two actor hole cards")
    community_cards = tuple(copy.deepcopy(state.get("community_cards", [])))
    hand_strength, draw_strength = visible_hand_features(
        own_cards, community_cards
    )
    action_events = [event for event in current_events if event.get("type") == "action"]
    initiative_actor = _latest_aggressive_actor(action_events)
    return NPCObservation(
        actor=npc_name,
        hole_cards=own_cards,
        community_cards=community_cards,
        street=state.get("round", "preflop"),
        position=_position_for_player(state, npc_name),
        public_players=public_players,
        public_events=current_events,
        stack=actor.get("chips", 0),
        effective_stack=_effective_stack(public_players, actor),
        big_blind=BIG_BLIND,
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
            pot_total=state.get("pot", 0) + sum(
                player.get("current_bet", 0)
                for player in state.get("players", [])
            ),
        ),
    )


def debug_view(state):
    return copy.deepcopy(state)
