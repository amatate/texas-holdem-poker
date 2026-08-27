import copy

from poker_engine import PUBLIC_EVENT_FIELDS, legal_actions_for_state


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


def debug_view(state):
    return copy.deepcopy(state)
