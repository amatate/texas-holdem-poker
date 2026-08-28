#!/usr/bin/env python3
import copy
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from uuid import uuid4

from npc_profiles import NPCProfile, generate_profiles


SCHEMA_VERSION = 2
EVENT_SCHEMA_VERSION = 2
DEFAULT_SESSION_PREFERENCES = {
    "auto_next_hand": True,
    "continue_after_fold": True,
    "show_stacks_after_hand": True,
}

PUBLIC_EVENT_FIELDS = {
    "action": {
        "street", "player", "action", "amount_added", "street_total",
        "stack_after", "pot_total", "next_player",
    },
    "street": {"street", "community_cards", "pot_total", "next_player"},
    "uncalled_return": {"player", "amount", "stack_after", "pot_total"},
    "showdown_player": {
        "player", "hole_cards", "hand_rank_name", "score_repr",
        "gross_payout", "invested", "uncalled_return", "net_result",
    },
    "pot_award": {"player", "amount", "stack_after", "pot_total"},
    "hand_finished": {"winners", "pot_total", "end_stacks"},
    "elimination": {"player"},
    "tournament_finished": {"winner"},
}

REQUIRED_EVENT_FIELDS = {
    event_type: set(fields) for event_type, fields in PUBLIC_EVENT_FIELDS.items()
}
LEGACY_OPTIONAL_EVENT_FIELDS = {
    "showdown_player": {
        "hole_cards", "gross_payout", "invested", "uncalled_return",
        "net_result",
    },
    "hand_finished": {"end_stacks"},
}
PUBLIC_EVENT_BASE_FIELDS = {
    "event_id", "event_schema_version", "type", "hand_count",
}

EVENT_CHIP_FIELDS = {
    "action": {"amount_added", "street_total", "stack_after", "pot_total"},
    "street": {"pot_total"},
    "uncalled_return": {"amount", "stack_after", "pot_total"},
    "showdown_player": set(),
    "pot_award": {"amount", "stack_after", "pot_total"},
    "hand_finished": {"pot_total"},
    "elimination": set(),
    "tournament_finished": set(),
}

# Card representation: Rank (2-A), Suit (s, h, d, c)
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
SUITS = 'shdc'
CANONICAL_CARDS = frozenset(f"{rank}{suit}" for rank in RANKS for suit in SUITS)
RANK_VALUES = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
    'J': 11, 'Q': 12, 'K': 13, 'A': 14
}
SMALL_BLIND = 5
BIG_BLIND = 10

CLI_VALUE_OPTIONS = {
    "--amount",
    "--player",
    "--players",
    "--seed",
    "--type",
}


class PokerEngineError(ValueError):
    error_code = "INTERNAL_ERROR"


class InvalidActionError(PokerEngineError):
    error_code = "INVALID_ACTION"


class InvalidStateError(PokerEngineError):
    error_code = "INVALID_STATE"


class CommandError(PokerEngineError):
    error_code = "COMMAND_ERROR"


class PersistenceError(PokerEngineError):
    error_code = "PERSISTENCE_ERROR"


class InternalEngineError(PokerEngineError):
    error_code = "INTERNAL_ERROR"


def has_unconsumed_cli_flag(argv, flag):
    index = 2
    while index < len(argv):
        token = argv[index]
        if token in CLI_VALUE_OPTIONS and index + 1 < len(argv):
            index += 2
            continue
        if token == flag:
            return True
        index += 1
    return False


def legal_actions_for_state(state, player_name):
    try:
        player = next(
            player for player in state.get("players", [])
            if player["name"] == player_name
        )
    except StopIteration as error:
        raise InvalidActionError(f"Unknown player: {player_name}") from error

    to_call = max(0, state["current_round_highest_bet"] - player["current_bet"])
    max_raise_to = player["current_bet"] + player["chips"]
    min_raise_to = state["current_round_highest_bet"] + state["last_raise_increment"]
    last_action_bet = player.get("last_action_bet")
    raising_is_open = (
        last_action_bet is None
        or state["current_round_highest_bet"] - last_action_bet
        >= state["last_raise_increment"]
    )
    can_raise = raising_is_open and max_raise_to >= min_raise_to
    actions = ["fold", "call" if to_call else "check"]
    if can_raise:
        actions.append("raise")
    can_all_in = player["chips"] and (
        max_raise_to <= state["current_round_highest_bet"]
        or raising_is_open
    )
    if can_all_in:
        actions.append("all_in")
    return {
        "actions": actions,
        "to_call": min(to_call, player["chips"]),
        "min_raise_to": min_raise_to if can_raise else None,
        "max_raise_to": max_raise_to,
        "can_raise": can_raise,
    }

class Card:
    def __init__(self, card_str):
        self.suit = card_str[-1]
        self.rank_str = card_str[:-1]
        self.value = RANK_VALUES[self.rank_str]

    def __repr__(self):
        return f"{self.rank_str}{self.suit}"

    def to_dict(self):
        return f"{self.rank_str}{self.suit}"

# 7-card Hand Evaluator
def evaluate_5_card_hand(cards):
    """
    Evaluates a 5-card hand and returns a tuple (hand_rank, tie_breakers)
    Ranks:
    8: Straight Flush
    7: Four of a Kind
    6: Full House
    5: Flush
    4: Straight
    3: Three of a Kind
    2: Two Pair
    1: One Pair
    0: High Card
    """
    values = sorted([c.value for c in cards], reverse=True)
    suits = [c.suit for c in cards]
    
    is_flush = len(set(suits)) == 1
    
    # Check straight
    is_straight = False
    straight_high = None
    unique_values = sorted(list(set(values)), reverse=True)
    if len(unique_values) == 5:
        if unique_values[0] - unique_values[4] == 4:
            is_straight = True
            straight_high = unique_values[0]
        elif unique_values == [14, 5, 4, 3, 2]: # Ace-low straight
            is_straight = True
            straight_high = 5

    counts = Counter(values)
    mc = counts.most_common()
    
    # Straight Flush
    if is_flush and is_straight:
        return (8, [straight_high])
        
    # Four of a Kind
    if mc[0][1] == 4:
        quad_rank = mc[0][0]
        kicker = mc[1][0]
        return (7, [quad_rank, kicker])
        
    # Full House
    if mc[0][1] == 3 and mc[1][1] >= 2:
        trip_rank = mc[0][0]
        pair_rank = mc[1][0]
        return (6, [trip_rank, pair_rank])
        
    # Flush
    if is_flush:
        return (5, values)
        
    # Straight
    if is_straight:
        return (4, [straight_high])
        
    # Three of a Kind
    if mc[0][1] == 3:
        trip_rank = mc[0][0]
        kickers = [item[0] for item in mc[1:]]
        return (3, [trip_rank] + sorted(kickers, reverse=True))
        
    # Two Pair
    if mc[0][1] == 2 and mc[1][1] == 2:
        pairs = sorted([mc[0][0], mc[1][0]], reverse=True)
        kicker = mc[2][0]
        return (2, pairs + [kicker])
        
    # One Pair
    if mc[0][1] == 2:
        pair_rank = mc[0][0]
        kickers = sorted([item[0] for item in mc[1:]], reverse=True)
        return (1, [pair_rank] + kickers)
        
    # High Card
    return (0, values)

def evaluate_7_card_hand(hole_cards, community_cards):
    all_cards = [Card(c) for c in (hole_cards + community_cards)]
    best_score = (-1, [])
    # Find the max score among all 5-card combinations of the 7 cards
    for comb in combinations(all_cards, 5):
        score = evaluate_5_card_hand(comb)
        if score > best_score:
            best_score = score
    return best_score

# Helper to check if string rank is straight
def get_hand_rank_name(rank_code):
    names = {
        8: "Straight Flush",
        7: "Four of a Kind",
        6: "Full House",
        5: "Flush",
        4: "Straight",
        3: "Three of a Kind",
        2: "Two Pair",
        1: "One Pair",
        0: "High Card"
    }
    return names.get(rank_code, "Unknown")

class PokerEngine:
    STATE_FILE = "game_state.json"

    def __init__(self, state_file=None):
        self.state_file = Path(state_file or os.environ.get("POKER_STATE_FILE") or self.STATE_FILE)
        self.state = {}

    @staticmethod
    def _derive_migration_seed(state):
        replay_identity = state.get("game_id")
        if replay_identity is None:
            replay_identity = json.dumps(
                state, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            )
        digest = hashlib.sha256(str(replay_identity).encode("utf-8")).digest()
        return int.from_bytes(digest[:16], "big")

    @staticmethod
    def _derive_migration_game_id(state):
        canonical_state = json.dumps(
            state, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        )
        digest = hashlib.sha256(
            f"poker-v2-migrated-game:{canonical_state}".encode("utf-8")
        ).hexdigest()
        return f"migrated-{digest[:32]}"

    @staticmethod
    def _derive_new_game_id(player_names, start_chips, rng_seed, dealer_button):
        """Own the stable identity used only by explicitly replayable new games."""
        identity = json.dumps(
            {
                "dealer_button": dealer_button,
                "players": list(player_names),
                "rng_seed": rng_seed,
                "start_chips": start_chips,
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        digest = hashlib.sha256(
            f"poker-v2-replay-game:{identity}".encode("utf-8")
        ).hexdigest()
        return f"replay-{digest[:32]}"

    def _consume_rng(self, state=None):
        state = self.state if state is None else state
        seed = state.get("rng_seed")
        counter = state.get("rng_counter")
        self._require_integer(seed, "rng_seed")
        self._require_integer(counter, "rng_counter")
        if counter < 0:
            raise InvalidStateError("rng_counter cannot be negative")
        stream_seed = hashlib.sha256(f"{seed}:{counter}".encode("ascii")).digest()
        state["rng_counter"] = counter + 1
        return random.Random(int.from_bytes(stream_seed, "big"))

    @staticmethod
    def _validate_player_names(player_names):
        seen = set()
        for name in player_names:
            if type(name) is not str or not name.strip():
                raise InvalidStateError("each player must have a non-empty player name")
            if name in seen:
                raise InvalidStateError(f"duplicate player name: {name}")
            seen.add(name)

    @staticmethod
    def _validate_state_shape(state):
        if type(state) is not dict:
            raise InvalidStateError("state must be a JSON object")
        players = state.get("players", [])
        if type(players) is not list:
            raise InvalidStateError("players must be a list")
        if any(type(player) is not dict for player in players):
            raise InvalidStateError("each player must be an object")

    @staticmethod
    def _validate_cards(state):
        deck = state.get("deck", [])
        community_cards = state.get("community_cards", [])
        if type(deck) is not list:
            raise InvalidStateError("deck must be a list of card codes")
        if type(community_cards) is not list:
            raise InvalidStateError("community_cards must be a list of card codes")
        if len(community_cards) > 5:
            raise InvalidStateError("a hand may have at most 5 community cards")

        dealt_cards = list(community_cards)
        for player in state.get("players", []):
            hole_cards = player.get("hole_cards", [])
            if type(hole_cards) is not list:
                raise InvalidStateError("hole_cards must be a list of card codes")
            if len(hole_cards) > 2:
                raise InvalidStateError(
                    f"{player.get('name', 'player')} may have at most 2 hole cards"
                )
            dealt_cards.extend(hole_cards)

        all_cards = deck + dealt_cards
        if len(all_cards) > 52:
            raise InvalidStateError("state tracks more than 52 cards")
        for card in all_cards:
            if type(card) is not str or card not in CANONICAL_CARDS:
                raise InvalidStateError(f"invalid card code: {card!r}")
        if len(deck) != len(set(deck)):
            raise InvalidStateError("duplicate card in deck")
        if len(dealt_cards) != len(set(dealt_cards)):
            raise InvalidStateError("duplicate card in dealt cards")
        if set(deck).intersection(dealt_cards):
            raise InvalidStateError("deck and dealt cards overlap")

    def migrate_state(self, state):
        self._validate_state_shape(state)
        if state.get("schema_version", 1) > SCHEMA_VERSION:
            raise InvalidStateError("state schema is newer than this engine")

        player_defaults = {
            "chips": 0,
            "hole_cards": [],
            "folded": False,
            "all_in": False,
            "eliminated": False,
            "current_bet": 0,
            "total_bet_in_hand": 0,
            "last_action": "",
            "has_acted": False,
        }
        for player in state.get("players", []):
            missing_last_action_bet = "last_action_bet" not in player
            for key, default in player_defaults.items():
                if key not in player:
                    player[key] = list(default) if isinstance(default, list) else default
            if missing_last_action_bet:
                player["last_action_bet"] = (
                    state.get("current_round_highest_bet", 0)
                    if player.get("has_acted")
                    or player.get("name") in state.get("raise_closed_for", [])
                    else None
                )

        if state.get("rng_seed") is None:
            state["rng_seed"] = self._derive_migration_seed(state)
        state.setdefault("rng_counter", max(0, state.get("hand_count", 0)))
        state.setdefault("strategy_rng_counter", 0)
        if state.get("game_id") is None:
            state["game_id"] = self._derive_migration_game_id(state)
        state.setdefault("event_log", [])
        state.setdefault("hand_summaries", [])
        state.setdefault("hand_start_stacks", {})
        state.setdefault("raise_closed_for", [])
        state.setdefault("tournament_finished", False)
        state.setdefault("tournament_winner", None)
        preferences = state.setdefault(
            "session_preferences", dict(DEFAULT_SESSION_PREFERENCES)
        )
        self._validate_session_preferences(preferences, allow_partial=True)
        for key, default in DEFAULT_SESSION_PREFERENCES.items():
            preferences.setdefault(key, default)
        npc_names = [
            player.get("name") for player in state.get("players", [])
            if player.get("name") != "You"
        ]
        generated_profiles = generate_profiles(npc_names, state["rng_seed"])
        for player in state.get("players", []):
            if player.get("name") == "You":
                player.pop("profile", None)
                player.pop("memory", None)
                player.pop("decision_traces", None)
                continue
            player.setdefault("profile", generated_profiles[player["name"]].to_dict())
            self._validated_npc_profile(player)
            player.setdefault("memory", {})
            memory = self._validated_npc_memory(player)
            if player["memory"]:
                player["memory"] = memory.to_dict()
            player.setdefault("decision_traces", [])
            if type(player["decision_traces"]) is not list:
                raise InvalidStateError("decision_traces must be a list")
            player["decision_traces"] = copy.deepcopy(
                player["decision_traces"][-200:]
            )
        if (
            "showdown_snapshot" not in state
            and state.get("finish_reason") == "showdown"
            and state.get("round") in ("finished", "showdown")
            and state.get("current_player", -1) == -1
            and "showdown_results" in state
        ):
            state["showdown_snapshot"] = copy.deepcopy(state["showdown_results"])
        if state.get("tournament_finished") and state.get("tournament_winner") is None:
            survivors = [
                player["name"] for player in state.get("players", [])
                if player.get("chips", 0) > 0
            ]
            if len(survivors) == 1:
                state["tournament_winner"] = survivors[0]
        self._validate_player_names([
            player.get("name") for player in state.get("players", [])
        ])
        self._validate_cards(state)
        state["initial_total_chips"] = state.get(
            "initial_total_chips",
            sum(p.get("chips", 0) + p.get("current_bet", 0) for p in state.get("players", []))
            + state.get("pot", 0),
        )
        state["schema_version"] = SCHEMA_VERSION
        return state

    def load_state(self):
        if self.state_file.exists():
            try:
                with self.state_file.open("r") as f:
                    loaded_state = json.load(f)
                migrated_state = self.migrate_state(loaded_state)
            except OSError:
                raise
            except InvalidStateError:
                raise
            except (KeyError, TypeError, ValueError) as error:
                raise InvalidStateError(str(error)) from error
            self.state = migrated_state
        else:
            self.state = {}

    def save_state(self):
        self.save_state_atomic(self.state)

    def save_state_atomic(self, state=None):
        state = self.state if state is None else state
        directory = self.state_file.parent
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory, delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(state, temporary_file, indent=2)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.state_file)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

    def apply_and_save(self, transition):
        original = self.state
        candidate = copy.deepcopy(original)
        self.state = candidate
        try:
            result = transition(candidate)
            self.validate_invariants(candidate, previous_state=original)
            self.save_state_atomic(candidate)
            return result
        except (PokerEngineError, OSError):
            self.state = original
            raise
        except ValueError as error:
            self.state = original
            raise InvalidStateError(str(error)) from error
        except Exception:
            self.state = original
            raise

    @staticmethod
    def _validate_session_preferences(preferences, *, allow_partial=False):
        if type(preferences) is not dict:
            raise InvalidStateError("session preferences must be a JSON object")
        unexpected = set(preferences) - set(DEFAULT_SESSION_PREFERENCES)
        if unexpected:
            raise InvalidStateError(
                f"unsupported session preferences: {sorted(unexpected)}"
            )
        if not allow_partial:
            missing = set(DEFAULT_SESSION_PREFERENCES) - set(preferences)
            if missing:
                raise InvalidStateError(
                    f"missing session preferences: {sorted(missing)}"
                )
        for key, value in preferences.items():
            if type(value) is not bool:
                raise InvalidStateError(
                    f"session preference {key} must be a boolean"
                )

    def session_preference(self, key):
        if key not in DEFAULT_SESSION_PREFERENCES:
            raise InvalidStateError(f"unsupported session preference: {key}")
        preferences = self.state.get("session_preferences", {})
        self._validate_session_preferences(preferences)
        return preferences[key]

    def set_session_preferences(self, updates):
        """Validate and atomically persist an exact-boolean preference patch."""
        if type(updates) is not dict:
            raise InvalidActionError("preference updates must be a JSON object")
        unexpected = set(updates) - set(DEFAULT_SESSION_PREFERENCES)
        if unexpected:
            raise InvalidActionError(
                f"unsupported session preferences: {sorted(unexpected)}"
            )
        for key, value in updates.items():
            if type(value) is not bool:
                raise InvalidActionError(
                    f"session preference {key} must be a boolean"
                )

        def transition(state):
            preferences = dict(state.get("session_preferences", {}))
            self._validate_session_preferences(preferences)
            preferences.update(updates)
            state["session_preferences"] = preferences
            return copy.deepcopy(preferences)

        return self.apply_and_save(transition)

    def pot_total(self, state=None):
        state = self.state if state is None else state
        return state.get("pot", 0) + sum(
            player.get("current_bet", 0) for player in state.get("players", [])
        )

    @staticmethod
    def _require_integer(value, field):
        if type(value) is not int:
            raise InvalidStateError(f"{field} must be an integer")

    def append_event(self, event_type="action", *, state=None, **fields):
        state = self.state if state is None else state
        if event_type not in PUBLIC_EVENT_FIELDS:
            raise InvalidStateError(f"unsupported public event type: {event_type}")

        unexpected = set(fields) - PUBLIC_EVENT_FIELDS[event_type]
        if unexpected:
            raise InvalidStateError(
                f"private or unsupported fields for {event_type}: {sorted(unexpected)}"
            )
        missing = REQUIRED_EVENT_FIELDS[event_type] - set(fields)
        if missing:
            raise InvalidStateError(
                f"{event_type} event missing required fields: {sorted(missing)}"
            )
        for field in EVENT_CHIP_FIELDS[event_type]:
            self._require_integer(fields[field], f"event {field}")
        if "end_stacks" in fields:
            self._validate_end_stacks(fields["end_stacks"], state=state)
        if event_type == "showdown_player":
            self._validate_showdown_event(fields)

        event_ids = [event.get("event_id", 0) for event in state.get("event_log", [])]
        event = {
            "event_id": max(event_ids, default=0) + 1,
            "event_schema_version": EVENT_SCHEMA_VERSION,
            "type": event_type,
            "hand_count": state.get("hand_count", 0),
        }
        event.update(copy.deepcopy(fields))
        state.setdefault("event_log", []).append(event)
        return event

    def validate_invariants(self, state=None, previous_state=None):
        state = self.state if state is None else state
        self._validate_state_shape(state)
        players = state.get("players", [])
        self._validate_player_names([player.get("name") for player in players])
        self._validate_cards(state)
        self._validate_session_preferences(state.get("session_preferences", {}))
        for field in (
            "pot", "initial_total_chips", "current_round_highest_bet",
            "last_raise_increment", "rng_seed", "rng_counter",
            "strategy_rng_counter",
        ):
            self._require_integer(state.get(field, 0), field)
        if state.get("rng_counter", 0) < 0:
            raise InvalidStateError("rng_counter cannot be negative")
        if state.get("strategy_rng_counter", 0) < 0:
            raise InvalidStateError("strategy_rng_counter cannot be negative")
        for player in players:
            for field in ("chips", "current_bet", "total_bet_in_hand"):
                self._require_integer(player.get(field, 0), field)
            if player.get("name") == "You":
                hidden_fields = {
                    "profile", "memory", "decision_traces",
                }.intersection(player)
                if hidden_fields:
                    raise InvalidStateError(
                        "human player cannot carry hidden NPC fields"
                    )
                continue
            self._validated_npc_profile(player)
            decision_traces = player.get("decision_traces", [])
            if type(decision_traces) is not list:
                raise InvalidStateError("decision_traces must be a list")
            if len(decision_traces) > 200:
                raise InvalidStateError("decision_traces must contain at most 200 entries")
            memory = self._validated_npc_memory(player)
            if memory.last_processed_hand > state.get("hand_count", 0):
                raise InvalidStateError(
                    "NPC memory cannot be ahead of the current hand"
                )
        for field in (
            "gross_payouts", "invested", "uncalled_returns", "net_results",
        ):
            for player_name, amount in state.get(field, {}).items():
                self._require_integer(amount, f"{field} for {player_name}")
        for side_pot in state.get("side_pots", []):
            self._require_integer(side_pot.get("amount"), "side pot amount")
            for player_name, amount in side_pot.get("payouts", {}).items():
                self._require_integer(amount, f"side pot payout for {player_name}")

        total_chips = sum(player.get("chips", 0) for player in players)
        total_bets = sum(player.get("current_bet", 0) for player in players)
        if total_chips + total_bets + state.get("pot", 0) != state.get("initial_total_chips", 0):
            raise InvalidStateError("chip conservation invariant failed")

        for player in players:
            for field in ("chips", "current_bet", "total_bet_in_hand"):
                if player.get(field, 0) < 0:
                    raise InvalidStateError(f"negative {field} for {player.get('name', 'player')}")

        if (
            previous_state is not None
            and state.get("hand_count") == previous_state.get("hand_count")
            and state.get("round") == previous_state.get("round")
        ):
            if state.get("current_round_highest_bet", 0) < previous_state.get(
                "current_round_highest_bet", 0
            ):
                raise InvalidStateError("current round highest bet cannot decrease")

        if previous_state is not None:
            original_events = previous_state.get("event_log", [])
            if state.get("event_log", [])[:len(original_events)] != original_events:
                raise InvalidStateError("event log prefix is immutable")
            if any(
                event.get("event_schema_version") is None
                for event in state.get("event_log", [])[len(original_events):]
            ):
                raise InvalidStateError(
                    "new public events require an event schema version"
                )
            if state.get("rng_counter", 0) < previous_state.get("rng_counter", 0):
                raise InvalidStateError("rng_counter cannot decrease")
            if state.get("strategy_rng_counter", 0) < previous_state.get(
                "strategy_rng_counter", 0
            ):
                raise InvalidStateError("strategy_rng_counter cannot decrease")
            if (
                "showdown_snapshot" in previous_state
                and state.get("hand_count") == previous_state.get("hand_count")
                and state.get("showdown_snapshot")
                != previous_state["showdown_snapshot"]
            ):
                raise InvalidStateError("showdown snapshot is immutable")

        current_player = state.get("current_player", -1)
        if state.get("round") in ("finished", "showdown"):
            if current_player != -1:
                raise InvalidStateError("completed hand cannot have a current actor")
        elif not isinstance(current_player, int) or not 0 <= current_player < len(players):
            raise InvalidStateError("active hand has no valid current actor")
        elif players[current_player].get("folded") or players[current_player].get("all_in") or players[current_player].get("eliminated"):
            raise InvalidStateError("current actor is not eligible to act")

        previous_event_id = 0
        for event in state.get("event_log", []):
            event_type = event.get("type")
            if event_type not in PUBLIC_EVENT_FIELDS:
                raise InvalidStateError("unsupported public event type")
            self._require_integer(event.get("event_id"), "event_id")
            self._require_integer(event.get("hand_count"), "event hand_count")
            event_version = event.get("event_schema_version")
            if event_version is None:
                required_fields = (
                    REQUIRED_EVENT_FIELDS[event_type]
                    - LEGACY_OPTIONAL_EVENT_FIELDS.get(event_type, set())
                )
            else:
                self._require_integer(event_version, "event_schema_version")
                if event_version != EVENT_SCHEMA_VERSION:
                    raise InvalidStateError("unsupported public event schema version")
                required_fields = REQUIRED_EVENT_FIELDS[event_type]
            missing = required_fields - set(event)
            if missing:
                raise InvalidStateError(
                    f"{event_type} event missing required fields: {sorted(missing)}"
                )
            for field in EVENT_CHIP_FIELDS[event_type]:
                self._require_integer(event[field], f"event {field}")
            if "end_stacks" in event:
                self._validate_end_stacks(event["end_stacks"], state=state)
            if event_type == "showdown_player":
                self._validate_showdown_event(event)
            if event.get("event_id", 0) <= previous_event_id:
                raise InvalidStateError("event ids must be monotonic")
            if set(event) - PUBLIC_EVENT_BASE_FIELDS - PUBLIC_EVENT_FIELDS[event_type]:
                raise InvalidStateError("event contains private fields")
            previous_event_id = event["event_id"]

    def _validate_showdown_event(self, event):
        snapshot_fields = LEGACY_OPTIONAL_EVENT_FIELDS["showdown_player"]
        present_snapshot_fields = snapshot_fields.intersection(event)
        if not present_snapshot_fields:
            return
        missing = snapshot_fields - set(event)
        if missing:
            raise InvalidStateError(
                f"showdown_player event missing snapshot fields: {sorted(missing)}"
            )
        hole_cards = event["hole_cards"]
        if (
            type(hole_cards) is not list
            or len(hole_cards) != 2
            or len(set(hole_cards)) != 2
            or any(card not in CANONICAL_CARDS for card in hole_cards)
        ):
            raise InvalidStateError(
                "showdown_player hole_cards must contain two distinct card codes"
            )
        for field in ("gross_payout", "invested", "uncalled_return"):
            self._require_integer(event[field], f"showdown_player {field}")
            if event[field] < 0:
                raise InvalidStateError(f"negative showdown_player {field}")
        self._require_integer(event["net_result"], "showdown_player net_result")
        if event["gross_payout"] - event["invested"] != event["net_result"]:
            raise InvalidStateError("showdown_player net result is inconsistent")
        if event["uncalled_return"] > event["gross_payout"]:
            raise InvalidStateError("showdown_player uncalled return exceeds payout")

    def _validate_end_stacks(self, end_stacks, *, state=None):
        state = self.state if state is None else state
        if type(end_stacks) is not dict:
            raise InvalidStateError("event end_stacks must be a JSON object")
        player_names = {player["name"] for player in state.get("players", [])}
        if set(end_stacks) != player_names:
            raise InvalidStateError("event end_stacks must include every player")
        for player_name, chips in end_stacks.items():
            self._require_integer(chips, f"end stack for {player_name}")
            if chips < 0:
                raise InvalidStateError(f"negative end stack for {player_name}")
        if sum(end_stacks.values()) != state.get("initial_total_chips"):
            raise InvalidStateError("event end_stacks violate chip conservation")

    def archive_hand_summary(self, state=None):
        state = self.state if state is None else state
        hand_count = state.get("hand_count", 0)
        if hand_count == 0 or state.get("round") not in ("finished", "showdown"):
            return
        summaries = state.setdefault("hand_summaries", [])
        if summaries and summaries[-1].get("hand_count") == hand_count:
            return
        hand_events = []
        for event in state.get("event_log", []):
            if event.get("hand_count") != hand_count:
                continue
            event_type = event.get("type")
            allowed_fields = (
                PUBLIC_EVENT_BASE_FIELDS
                | PUBLIC_EVENT_FIELDS.get(event_type, set())
            )
            hand_events.append({
                key: copy.deepcopy(value)
                for key, value in event.items()
                if key in allowed_fields
            })
        summaries.append({
            "hand_count": hand_count,
            "start_stacks": copy.deepcopy(state.get("hand_start_stacks", {})),
            "final_stacks": {player["name"]: player["chips"] for player in state["players"]},
            "community_cards": list(state.get("community_cards", [])),
            "showdown_results": copy.deepcopy(
                state.get("showdown_snapshot", state.get("showdown_results", []))
            ),
            "gross_payouts": copy.deepcopy(state.get("gross_payouts", {})),
            "invested": copy.deepcopy(state.get("invested", {})),
            "uncalled_returns": copy.deepcopy(state.get("uncalled_returns", {})),
            "net_results": copy.deepcopy(state.get("net_results", {})),
            "side_pots": copy.deepcopy(state.get("side_pots", [])),
            "winners": copy.deepcopy(state.get("winners", [])),
            "finish_reason": copy.deepcopy(state.get("finish_reason")),
            "last_action_desc": state.get("last_action_desc", ""),
            "events": hand_events,
            "actions": copy.deepcopy([
                event for event in hand_events if event.get("type") == "action"
            ]),
        })

    def print_state_json(self, viewer="You", debug=False):
        from state_views import debug_view, player_view

        output = (
            {"debug": debug_view(self.state)}
            if debug
            else {"public": player_view(self.state, viewer)}
        )
        print(json.dumps(output, indent=2, ensure_ascii=False))

    def get_current_player_name(self, state=None):
        state = self.state if state is None else state
        curr_idx = state.get("current_player")
        if curr_idx is None or curr_idx == -1:
            return None
        players = state.get("players", [])
        if 0 <= curr_idx < len(players):
            return players[curr_idx]["name"]
        return None

    def player_by_name(self, player_name, state=None):
        state = self.state if state is None else state
        for player in state.get("players", []):
            if player["name"] == player_name:
                return player
        raise InvalidStateError(f"Unknown player: {player_name}")

    def legal_actions(self, player_name):
        return legal_actions_for_state(self.state, player_name)

    @staticmethod
    def _classify_error(error):
        if isinstance(error, PokerEngineError):
            return error
        if isinstance(error, OSError):
            return PersistenceError(str(error))
        return InternalEngineError(str(error))

    @classmethod
    def error_result(cls, error, *, legal_actions=None):
        classified_error = cls._classify_error(error)
        retryable = (
            isinstance(classified_error, InvalidActionError)
            and legal_actions is not None
        )
        return {
            "ok": False,
            "error": {
                "code": classified_error.error_code,
                "message": str(classified_error),
            },
            "legal_actions": legal_actions if retryable else None,
            "retryable": retryable,
        }

    def invalid_action_result(self, error):
        classified_error = self._classify_error(error)
        if not isinstance(classified_error, InvalidActionError):
            return self.error_result(classified_error)

        try:
            current_player = self.get_current_player_name()
        except Exception as state_error:
            return self.error_result(state_error)
        if current_player is None:
            return self.error_result(
                InvalidStateError("active hand has no valid current actor")
            )
        try:
            legal_actions = self.legal_actions(current_player)
        except Exception as state_error:
            return self.error_result(state_error)
        return self.error_result(classified_error, legal_actions=legal_actions)

    def try_action(self, player_name, action_type, amount=0):
        try:
            self.validate_invariants()
        except Exception as error:
            return self.error_result(error)

        try:
            self.process_action(player_name, action_type, amount)
        except InvalidActionError as error:
            return self.invalid_action_result(error)
        except Exception as error:
            return self.error_result(error)

        from state_views import player_view

        try:
            state = player_view(self.state, player_name)
        except Exception as error:
            return self.error_result(error)
        return {"ok": True, "state": state}

    @staticmethod
    def _validated_npc_profile(player):
        if player.get("name") == "You":
            raise InvalidActionError(f"{player.get('name', 'player')} is not an NPC")
        if "profile" not in player:
            raise InvalidStateError(
                f"{player.get('name', 'NPC')} has no NPC profile"
            )
        try:
            profile = NPCProfile.from_dict(player["profile"])
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidStateError("NPC profile is malformed") from error
        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
            for value in profile.scalar_values()
        ):
            raise InvalidStateError("NPC profile parameters must be normalized")
        if (
            len(profile.size_preference) != 3
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0.0
                for value in profile.size_preference
            )
            or not math.isclose(sum(profile.size_preference), 1.0)
        ):
            raise InvalidStateError("NPC size preferences must be normalized")
        return profile

    @staticmethod
    def _validated_npc_memory(player):
        if player.get("name") == "You" or "memory" not in player:
            raise InvalidStateError(f"{player.get('name', 'player')} has no NPC memory")
        from npc_memory import MemoryValidationError, NPCMemory

        try:
            return NPCMemory.from_dict(player["memory"])
        except MemoryValidationError as error:
            raise InvalidStateError("NPC memory is malformed") from error

    def _strategy_rng(self, counter):
        game_id = self.state.get("game_id")
        seed = self.state.get("rng_seed")
        self._require_integer(seed, "rng_seed")
        self._require_integer(counter, "strategy_rng_counter")
        if type(game_id) is not str or not game_id:
            raise InvalidStateError("game_id must be a non-empty string")
        if counter < 0:
            raise InvalidStateError("strategy_rng_counter cannot be negative")
        digest = hashlib.sha256(
            f"{game_id}:{seed}:{counter}".encode("utf-8")
        ).digest()
        return random.Random(int.from_bytes(digest, "big"))

    def choose_npc_action(self, player_name):
        """Choose without consuming the persisted strategy stream."""
        from npc_strategy import choose_action
        from state_views import npc_observation

        self.validate_invariants()
        if self.get_current_player_name() != player_name:
            raise InvalidActionError(f"It is not {player_name}'s turn.")
        player = self.player_by_name(player_name)
        profile = self._validated_npc_profile(player)
        counter = self.state["strategy_rng_counter"]
        observation = npc_observation(
            self.state, player_name, self.legal_actions(player_name)
        )
        decision = choose_action(
            observation, profile, copy.deepcopy(player.get("memory", {})),
            self._strategy_rng(counter),
        )
        return decision, counter

    def _validate_npc_decision(self, player_name, decision, expected_counter):
        from npc_strategy import NPCDecision

        self._require_integer(expected_counter, "expected strategy counter")
        if expected_counter != self.state.get("strategy_rng_counter"):
            raise InvalidActionError("stale NPC strategy counter")
        if self.get_current_player_name() != player_name:
            raise InvalidActionError(f"It is not {player_name}'s turn.")
        player = self.player_by_name(player_name)
        self._validated_npc_profile(player)
        if not isinstance(decision, NPCDecision):
            raise InvalidActionError("NPC decision has an invalid type")
        legal = self.legal_actions(player_name)
        strategy_actions = set(legal["actions"])
        if legal["to_call"] == 0 and "check" in strategy_actions:
            strategy_actions.discard("fold")
        if decision.action not in strategy_actions:
            raise InvalidActionError(
                f"Action {decision.action} is not legal for {player_name}."
            )
        if decision.action == "raise":
            if type(decision.amount) is not int:
                raise InvalidActionError("NPC raise amount must be an integer")
            if not legal["min_raise_to"] <= decision.amount <= legal["max_raise_to"]:
                raise InvalidActionError("NPC raise amount is outside legal bounds")
        elif decision.amount is not None:
            raise InvalidActionError("only an NPC raise may include an amount")
        trace = decision.private_trace
        if type(trace) is not dict:
            raise InvalidActionError("NPC private trace must be an object")
        reserved_trace_fields = {
            "player", "hand_count", "street", "action", "amount",
            "counter", "strategy_rng_counter",
        }
        if reserved_trace_fields.intersection(trace):
            raise InvalidActionError("NPC private trace contains reserved audit fields")
        weights = trace.get("weights")
        draw = trace.get("draw")
        if (
            type(weights) is not dict
            or decision.action not in weights
            or set(weights) != strategy_actions
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0.0
                for value in weights.values()
            )
            or weights.get(decision.action, 0.0) <= 0.0
            or not math.isclose(sum(weights.values()), 1.0)
            or type(draw) not in (int, float)
            or not math.isfinite(draw)
            or not 0.0 <= draw <= 1.0
        ):
            raise InvalidActionError("NPC private trace is malformed")
        try:
            json.dumps(trace)
        except (TypeError, ValueError) as error:
            raise InvalidActionError("NPC private trace is not serializable") from error
        return player

    def try_npc_action(self, player_name, decision, expected_counter):
        try:
            self.validate_invariants()
        except Exception as error:
            return self.error_result(error)

        def transition(_state):
            player = self._validate_npc_decision(
                player_name, decision, expected_counter
            )
            event_count = len(self.state.get("event_log", []))
            self._process_action(
                player_name,
                decision.action,
                decision.amount if decision.amount is not None else 0,
            )
            public_action = next(
                (
                    event for event in self.state.get("event_log", [])[event_count:]
                    if event.get("type") == "action"
                    and event.get("player") == player_name
                ),
                None,
            )
            if public_action is None:
                raise InvalidStateError("NPC action did not produce a public action event")
            trace = {
                **copy.deepcopy(decision.private_trace),
                "player": public_action["player"],
                "hand_count": public_action["hand_count"],
                "street": public_action["street"],
                "action": public_action["action"],
                "amount": public_action["amount_added"],
                "strategy_rng_counter": expected_counter,
            }
            traces = player.setdefault("decision_traces", [])
            traces.append(trace)
            player["decision_traces"] = traces[-200:]
            self.state["strategy_rng_counter"] = expected_counter + 1

        try:
            self.apply_and_save(transition)
        except InvalidActionError as error:
            return self.invalid_action_result(error)
        except Exception as error:
            return self.error_result(error)

        from state_views import public_view

        try:
            state = public_view(self.state)
        except Exception as error:
            return self.error_result(error)
        return {"ok": True, "state": state}

    def init_game(
        self,
        player_names,
        start_chips=1000,
        rng_seed=None,
        dealer_button=None,
        deterministic_game_identity=False,
    ):
        player_names = list(player_names)
        self._validate_player_names(player_names)
        if type(deterministic_game_identity) is not bool:
            raise InvalidStateError("deterministic_game_identity must be a boolean")
        actual_seed = (
            random.SystemRandom().getrandbits(128)
            if rng_seed is None else rng_seed
        )
        self._require_integer(actual_seed, "rng_seed")
        initial_rng = random.Random(actual_seed)
        npc_profiles = generate_profiles(
            [name for name in player_names if name != "You"], actual_seed
        )
        if dealer_button is not None:
            self._require_integer(dealer_button, "dealer_button")
            if not 0 <= dealer_button < len(player_names):
                raise InvalidStateError("dealer_button must name a player seat")
        players = []
        for name in player_names:
            player = {
                "name": name,
                "chips": start_chips,
                "hole_cards": [],
                "folded": False,
                "all_in": False,
                "eliminated": False,
                "current_bet": 0,
                "total_bet_in_hand": 0,
                "last_action": "",
                "has_acted": False,
                "last_action_bet": None,
            }
            if name != "You":
                player.update(
                    profile=npc_profiles[name].to_dict(),
                    memory={},
                    decision_traces=[],
                )
            players.append(player)
        
        self.state = {
            "schema_version": SCHEMA_VERSION,
            "game_id": (
                self._derive_new_game_id(
                    player_names, start_chips, actual_seed, dealer_button
                )
                if deterministic_game_identity
                else str(uuid4())
            ),
            "rng_seed": actual_seed,
            "rng_counter": 0,
            "strategy_rng_counter": 0,
            "initial_total_chips": start_chips * len(players),
            "event_log": [],
            "hand_summaries": [],
            "hand_start_stacks": {},
            "session_preferences": dict(DEFAULT_SESSION_PREFERENCES),
            "hand_count": 0,
            # start_next_hand advances the button before a hand. Preserve the
            # existing seeded path, while an injected seat is made the dealer.
            "dealer_button": (
                initial_rng.randint(0, len(players) - 1)
                if dealer_button is None else (dealer_button - 1) % len(players)
            ),
            "players": players,
            "deck": [],
            "community_cards": [],
            "pot": 0,
            "current_round_highest_bet": 0,
            "raise_closed_for": [],
            "current_player": -1,
            "round": "finished", # Will transition to preflop on next_hand
            "tournament_finished": False,
            "tournament_winner": None,
            "last_action_desc": "Game initialized."
        }
        self.start_next_hand()

    def start_next_hand(self):
        return self.apply_and_save(lambda _state: self._start_next_hand())

    def finalize_completed_hand(self):
        """Persist lifecycle facts for one finished hand without dealing."""
        def transition(_state):
            self._record_completed_hand_lifecycle()
            self.archive_hand_summary()

        return self.apply_and_save(transition)

    def _append_lifecycle_event_once(self, event_type, **fields):
        hand_count = self.state.get("hand_count", 0)
        existing = [
            event for event in self.state.get("event_log", [])
            if event.get("type") == event_type
            and event.get("hand_count") == hand_count
        ]
        matching = [
            event for event in existing
            if all(event.get(key) == value for key, value in fields.items())
        ]
        if matching:
            if len(matching) != 1:
                raise InvalidStateError(f"duplicate {event_type} lifecycle event")
            return matching[0]
        if event_type == "tournament_finished" and existing:
            raise InvalidStateError(f"conflicting {event_type} lifecycle event")
        return self.append_event(event_type, **fields)

    def _record_completed_hand_lifecycle(self):
        if (
            self.state.get("hand_count", 0) <= 0
            or self.state.get("round") not in ("finished", "showdown")
        ):
            return

        if (
            self.state.get("finish_reason") == "showdown"
            and "showdown_snapshot" not in self.state
        ):
            self.state["showdown_snapshot"] = copy.deepcopy(
                self.state.get("showdown_results", [])
            )

        for player in self.state["players"]:
            player["eliminated"] = player["chips"] <= 0
            elimination_recorded = any(
                event.get("type") == "elimination"
                and event.get("player") == player["name"]
                for event in self.state.get("event_log", [])
            )
            if player["eliminated"] and not elimination_recorded:
                self._append_lifecycle_event_once(
                    "elimination", player=player["name"]
                )

        survivors = [
            player["name"] for player in self.state["players"]
            if player["chips"] > 0
        ]
        self.state["tournament_finished"] = len(survivors) <= 1
        self.state["tournament_winner"] = (
            survivors[0] if len(survivors) == 1 else None
        )
        if self.state["tournament_finished"]:
            self._append_lifecycle_event_once(
                "tournament_finished", winner=self.state["tournament_winner"]
            )
            winner = self.state["tournament_winner"] or "No one"
            self.state["last_action_desc"] = (
                f"Game Over! {winner} wins the tournament!"
            )
        self._update_npc_memories_for_completed_hand()

    def _update_npc_memories_for_completed_hand(self):
        """Apply one public-only, RNG-free memory update per NPC and hand."""
        if (
            self.state.get("hand_count", 0) <= 0
            or self.state.get("round") not in ("finished", "showdown")
        ):
            return

        from npc_memory import decay_memory, update_memory
        from state_views import public_events_for_hand

        hand_count = self.state["hand_count"]
        public_events = public_events_for_hand(self.state, hand_count)
        for player in self.state.get("players", []):
            if player.get("name") == "You" or "profile" not in player:
                continue
            memory = self._validated_npc_memory(player)
            if memory.last_processed_hand == hand_count:
                continue
            if memory.last_processed_hand > hand_count:
                raise InvalidStateError("NPC memory marker moved backwards")
            updated = update_memory(
                memory,
                public_events,
                observer=player["name"],
            )
            updated.last_processed_hand = hand_count
            player["memory"] = decay_memory(updated).to_dict()

    def _start_next_hand(self):
        players = self.state["players"]
        self._record_completed_hand_lifecycle()
        self.archive_hand_summary()
        if self.state.get("tournament_finished"):
            self.state["round"] = "finished"
            self.state["current_player"] = -1
            return

        self.state["tournament_finished"] = False
        self.state["tournament_winner"] = None
        for settlement_field in (
            "showdown_results", "showdown_snapshot", "finish_reason",
            "gross_payouts", "invested", "uncalled_returns", "net_results",
            "side_pots", "winners",
        ):
            self.state.pop(settlement_field, None)
        
        # Mark seats that will be skipped by the next deal.
        for p in players:
            if p["chips"] <= 0:
                p["eliminated"] = True
                p["folded"] = True
                p["all_in"] = False
            else:
                p["eliminated"] = False
                p["folded"] = False
                p["all_in"] = False
            p["current_bet"] = 0
            p["total_bet_in_hand"] = 0
            p["hole_cards"] = []
            p["last_action"] = ""
            p["has_acted"] = False
            p["last_action_bet"] = None

        # Advance the button to the next seat that remains in the tournament.
        self.state["dealer_button"] = self.next_live_index(self.state["dealer_button"])
        
        # Prepare deck
        deck = [f"{r}{s}" for r in RANKS for s in SUITS]
        self._consume_rng().shuffle(deck)
        self.state["deck"] = deck
        self.state["hand_start_stacks"] = {
            player["name"]: player["chips"] for player in players
        }
        
        # Deal hole cards
        for p in players:
            if not p["eliminated"]:
                p["hole_cards"] = [self.state["deck"].pop(), self.state["deck"].pop()]

        self.state["community_cards"] = []
        self.state["pot"] = 0
        self.state["hand_count"] += 1
        self.state["round"] = "preflop"
        
        # Post Blinds
        sb_amt = SMALL_BLIND
        bb_amt = BIG_BLIND
        sb_idx, bb_idx, preflop_first, _postflop_first = self.position_indices()
        self.state["small_blind_index"] = sb_idx
        self.state["big_blind_index"] = bb_idx
        
        # SB Post
        sb_player = players[sb_idx]
        sb_post = min(sb_amt, sb_player["chips"])
        sb_player["chips"] -= sb_post
        sb_player["current_bet"] = sb_post
        sb_player["total_bet_in_hand"] = sb_post
        sb_player["last_action"] = f"Posts SB {sb_post}"
        if sb_player["chips"] == 0:
            sb_player["all_in"] = True
            
        # BB Post
        bb_player = players[bb_idx]
        bb_post = min(bb_amt, bb_player["chips"])
        bb_player["chips"] -= bb_post
        bb_player["current_bet"] = bb_post
        bb_player["total_bet_in_hand"] = bb_post
        bb_player["last_action"] = f"Posts BB {bb_post}"
        if bb_player["chips"] == 0:
            bb_player["all_in"] = True

        self.state["current_round_highest_bet"] = max(sb_post, bb_post)
        self.state["last_raise_increment"] = BIG_BLIND
        self.state["raise_closed_for"] = []
        
        # In preflop, action starts left of the Big Blind (or the button
        # itself in heads-up play).  Skip a blind that is already all-in.
        self.state["current_player"] = self.first_eligible_index(preflop_first)
        self.state["last_action_desc"] = f"Hand #{self.state['hand_count']} started. Blinds posted: SB {sb_player['name']} ({sb_post}), BB {bb_player['name']} ({bb_post})."
        
        # Reset other players' has_acted flags (SB and BB haven't fully acted yet)
        for p in players:
            p["has_acted"] = False
            
        # Check if pre-flop betting is already settled (e.g. if everyone is all-in)
        self.check_betting_round_settled()
        if self.state.get("round") in ("finished", "showdown"):
            self._record_completed_hand_lifecycle()
            if self.state.get("tournament_finished"):
                self.archive_hand_summary()

    def live_player_indices(self):
        return [
            index for index, player in enumerate(self.state["players"])
            if not player.get("eliminated", False)
        ]

    def next_live_index(self, start_idx):
        players = self.state["players"]
        num_players = len(players)
        if not self.live_player_indices():
            return -1
        idx = (start_idx + 1) % num_players
        for _ in range(num_players):
            p = players[idx]
            if not p["eliminated"]:
                return idx
            idx = (idx + 1) % num_players
        return -1

    def position_indices(self):
        live = self.live_player_indices()
        if len(live) < 2:
            return -1, -1, -1, -1

        button = self.state["dealer_button"]
        if button not in live:
            button = self.next_live_index(button)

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

    @staticmethod
    def can_act(player):
        return not (
            player.get("eliminated", False)
            or player.get("folded", False)
            or player.get("all_in", False)
        )

    def first_eligible_index(self, start_idx):
        if start_idx == -1:
            return -1
        players = self.state["players"]
        idx = start_idx
        for _ in range(len(players)):
            if not players[idx].get("eliminated", False) and self.can_act(players[idx]):
                return idx
            idx = self.next_live_index(idx)
            if idx == -1:
                return -1
        return -1

    def find_next_active_player(self, start_idx):
        return self.first_eligible_index(self.next_live_index(start_idx))

    def process_action(self, player_name, action_type, amount=0):
        return self.apply_and_save(
            lambda _state: self._process_action(player_name, action_type, amount)
        )

    def _close_raising_for(self, player_name):
        closed = self.state.setdefault("raise_closed_for", [])
        if player_name not in closed:
            closed.append(player_name)

    def _reopen_raising_after_full_raise(self, player_name):
        self.state["raise_closed_for"] = []
        for player in self.state["players"]:
            if player["name"] != player_name:
                player["has_acted"] = False

    def _sync_raise_closed_for(self):
        highest_bet = self.state["current_round_highest_bet"]
        full_raise_increment = self.state["last_raise_increment"]
        self.state["raise_closed_for"] = [
            player["name"]
            for player in self.state["players"]
            if player.get("last_action_bet") is not None
            and highest_bet - player["last_action_bet"] < full_raise_increment
        ]

    def _process_action(self, player_name, action_type, amount=0):
        players = self.state["players"]
        curr_idx = self.state["current_player"]
        
        if curr_idx == -1:
            raise InvalidStateError("No active hand is playing. Run next_hand or init.")

        curr_player = players[curr_idx]
        if curr_player["name"] != player_name:
            raise InvalidActionError(f"It is {curr_player['name']}'s turn, not {player_name}'s.")

        if type(amount) is not int:
            raise InvalidActionError("amount must be an integer")
        legal = self.legal_actions(player_name)
        if action_type == "call" and "check" in legal["actions"]:
            action_type = "check"
        if action_type not in legal["actions"]:
            if action_type == "check" and legal["to_call"]:
                raise InvalidActionError(f"Cannot check. Must call {legal['to_call']} or fold.")
            raise InvalidActionError(f"Action {action_type} is not legal for {player_name}.")

        highest_bet = self.state["current_round_highest_bet"]
        action_desc = ""
        amount_added = 0
        action_street = self.state["round"]

        if action_type == "fold":
            curr_player["folded"] = True
            curr_player["has_acted"] = True
            self._close_raising_for(player_name)
            curr_player["last_action"] = "Fold"
            action_desc = f"{player_name} folds."
            
        elif action_type == "check":
            curr_player["last_action"] = "Check"
            curr_player["has_acted"] = True
            self._close_raising_for(player_name)
            action_desc = f"{player_name} checks."
            
        elif action_type == "call":
            call_amt = legal["to_call"]
            amount_added = call_amt
            curr_player["chips"] -= call_amt
            curr_player["current_bet"] += call_amt
            curr_player["total_bet_in_hand"] += call_amt
            curr_player["has_acted"] = True
            self._close_raising_for(player_name)
            
            if curr_player["chips"] == 0:
                curr_player["all_in"] = True
                curr_player["last_action"] = f"Calls {call_amt} (All-in)"
                action_desc = f"{player_name} calls {call_amt} and is All-in!"
            else:
                curr_player["last_action"] = f"Calls {call_amt}"
                action_desc = f"{player_name} calls {call_amt}."
                
        elif action_type == "raise":
            if amount < legal["min_raise_to"] or amount > legal["max_raise_to"]:
                raise InvalidActionError(
                    f"Raise amount must be between {legal['min_raise_to']} "
                    f"and {legal['max_raise_to']}."
                )

            raise_added = amount - curr_player["current_bet"]

            amount_added = raise_added
            curr_player["chips"] -= raise_added
            curr_player["current_bet"] += raise_added
            curr_player["total_bet_in_hand"] += raise_added
            curr_player["has_acted"] = True
            
            raise_increment = amount - highest_bet
            self.state["last_raise_increment"] = raise_increment
            self.state["current_round_highest_bet"] = amount
            self._reopen_raising_after_full_raise(player_name)

            if curr_player["chips"] == 0:
                curr_player["all_in"] = True
                curr_player["last_action"] = f"Raises to {amount} (All-in)"
                action_desc = f"{player_name} raises to {amount} and is All-in!"
            else:
                curr_player["last_action"] = f"Raises to {amount}"
                action_desc = f"{player_name} raises to {amount}."
        elif action_type == "all_in":
            target_total = legal["max_raise_to"]
            amount_added = curr_player["chips"]
            curr_player["chips"] = 0
            curr_player["current_bet"] = target_total
            curr_player["total_bet_in_hand"] += amount_added
            curr_player["has_acted"] = True
            curr_player["all_in"] = True

            if target_total <= highest_bet:
                action_type = "all_in_call"
                self._close_raising_for(player_name)
                curr_player["last_action"] = f"All-in calls to {target_total}"
                action_desc = f"{player_name} is All-in for {target_total}."
            else:
                raise_increment = target_total - highest_bet
                self.state["current_round_highest_bet"] = target_total
                if raise_increment < self.state["last_raise_increment"]:
                    action_type = "all_in_raise_short"
                    for player in players:
                        if player["has_acted"]:
                            self._close_raising_for(player["name"])
                    curr_player["last_action"] = f"All-in raises to {target_total}"
                    action_desc = f"{player_name} raises All-in to {target_total}."
                else:
                    action_type = "all_in_raise"
                    self.state["last_raise_increment"] = raise_increment
                    self._reopen_raising_after_full_raise(player_name)
                    curr_player["last_action"] = f"All-in raises to {target_total}"
                    action_desc = f"{player_name} raises All-in to {target_total}."
        else:
            raise InvalidActionError(f"Unknown action type: {action_type}")

        curr_player["last_action_bet"] = self.state["current_round_highest_bet"]
        self._sync_raise_closed_for()
        self.state["last_action_desc"] = action_desc
        street_total = curr_player["current_bet"]
        stack_after = curr_player["chips"]
        pot_after_action = self.pot_total()

        # Check if hand immediately ends because only one player is left
        active_players = [p for p in players if not p["folded"] and not p["eliminated"]]
        if len(active_players) == 1:
            winner = active_players[0]
            deferred_finish_events = []
            result = self._settle_contributions(
                eligible_names=[winner["name"]],
                finish_reason="all_others_folded",
                deferred_events=deferred_finish_events,
            )
            self.state["last_action_desc"] = (
                f"{action_desc} Everyone else folded. {winner['name']} wins "
                f"{result['gross_payouts'][winner['name']]} chips."
            )
            self.append_event(
                player=player_name,
                action=action_type,
                amount_added=amount_added,
                street=action_street,
                street_total=street_total,
                stack_after=stack_after,
                pot_total=pot_after_action,
                next_player=self.get_current_player_name(),
            )
            for event_type, event_fields in deferred_finish_events:
                self.append_event(event_type, **event_fields)
            self._update_npc_memories_for_completed_hand()
            return

        # Check if betting round is settled
        deferred_street_events = []
        settled = self.check_betting_round_settled(deferred_street_events)
        if not settled:
            self.state["current_player"] = self.find_next_active_player(curr_idx)
        self.append_event(
            player=player_name,
            action=action_type,
            amount_added=amount_added,
            street=action_street,
            street_total=street_total,
            stack_after=stack_after,
            pot_total=pot_after_action,
            next_player=self.get_current_player_name(),
        )
        for event_type, event_fields in deferred_street_events:
            self.append_event(event_type, **event_fields)
        if self.state.get("round") in ("finished", "showdown"):
            self._update_npc_memories_for_completed_hand()

    def betting_round_complete(self):
        actors = [player for player in self.state["players"] if self.can_act(player)]
        if not actors:
            return True
        highest_bet = self.state["current_round_highest_bet"]
        if len(actors) == 1:
            return actors[0]["current_bet"] == highest_bet
        return all(
            player["has_acted"] and player["current_bet"] == highest_bet
            for player in actors
        )

    def reset_betting_round(self):
        for player in self.state["players"]:
            player["current_bet"] = 0
            player["has_acted"] = False
            player["last_action_bet"] = None
        self.state["current_round_highest_bet"] = 0
        self.state["last_raise_increment"] = BIG_BLIND
        self.state["raise_closed_for"] = []

    def check_betting_round_settled(self, deferred_street_events=None):
        if not self.betting_round_complete():
            return False

        self.state["pot"] += sum(
            player["current_bet"] for player in self.state["players"]
        )
        self.reset_betting_round()
        self.advance_round(deferred_street_events)
        return True

    def advance_round(self, deferred_street_events=None):
        curr_round = self.state["round"]
        eligible_actor_count = sum(
            self.can_act(player) for player in self.state["players"]
        )
        if eligible_actor_count < 2:
            while curr_round in ("preflop", "flop", "turn"):
                curr_round = self.deal_next_street(
                    curr_round, deferred_street_events, auto_runout=True
                )
                self.reset_betting_round()
            self.state["round"] = "showdown"
            self.execute_showdown(deferred_events=deferred_street_events)
            return

        if curr_round in ("preflop", "flop", "turn"):
            self.deal_next_street(curr_round, deferred_street_events)
        elif curr_round == "river":
            self.state["round"] = "showdown"
            self.execute_showdown(deferred_events=deferred_street_events)

    def deal_next_street(self, current_street, deferred_street_events=None, auto_runout=False):
        deck = self.state["deck"]
        if current_street == "preflop":
            next_street, card_count = "flop", 3
        elif current_street == "flop":
            next_street, card_count = "turn", 1
        elif current_street == "turn":
            next_street, card_count = "river", 1
        else:
            raise InvalidStateError(f"Cannot deal a street after {current_street}.")

        deck.pop()
        newly_public_cards = [deck.pop() for _ in range(card_count)]
        self.state["community_cards"].extend(newly_public_cards)
        self.state["round"] = next_street
        self.state["current_player"] = (
            -1 if auto_runout else self.find_first_active_player_postflop()
        )
        self.state["last_action_desc"] += f" Transition to {next_street.title()}."
        street_event = {
            "street": next_street,
            "community_cards": newly_public_cards,
            "pot_total": self.pot_total(),
            "next_player": self.get_current_player_name(),
        }
        if deferred_street_events is None:
            self.append_event("street", **street_event)
        else:
            deferred_street_events.append(("street", street_event))
        return next_street

    def find_first_active_player_postflop(self):
        _small_blind, _big_blind, _preflop_first, postflop_first = self.position_indices()
        return self.first_eligible_index(postflop_first)

    def build_side_pots(self, contributions, eligible_names):
        levels = sorted({amount for amount in contributions.values() if amount > 0})
        previous = 0
        pots = []
        eligible_names = set(eligible_names)
        for level in levels:
            contributors = [
                name for name, amount in contributions.items() if amount >= level
            ]
            amount = (level - previous) * len(contributors)
            eligible = [name for name in contributors if name in eligible_names]
            pots.append({
                "amount": amount,
                "contributors": contributors,
                "eligible": eligible,
            })
            previous = level
        return pots

    def _names_left_of_button(self, names):
        seats = {
            player["name"]: index for index, player in enumerate(self.state["players"])
        }
        button = self.state.get("dealer_button", 0)
        seat_count = len(self.state["players"])
        return sorted(names, key=lambda name: (seats[name] - button - 1) % seat_count)

    @staticmethod
    def _remove_uncalled_excess(contributions):
        adjusted = dict(contributions)
        positive = [
            (amount, name) for name, amount in contributions.items() if amount > 0
        ]
        if not positive:
            return {}, adjusted

        highest = max(amount for amount, _name in positive)
        highest_names = [name for amount, name in positive if amount == highest]
        if len(highest_names) != 1:
            return {}, adjusted

        owner = highest_names[0]
        second_highest = max(
            (amount for amount, name in positive if name != owner), default=0
        )
        excess = highest - second_highest
        if excess <= 0:
            return {}, adjusted
        adjusted[owner] -= excess
        return {owner: excess}, adjusted

    def _allocate_side_pots(self, side_pots, player_scores=None):
        for pot in side_pots:
            eligible = pot["eligible"]
            if not eligible:
                raise InvalidStateError("contested pot has no eligible player")
            if player_scores is None:
                if len(eligible) != 1:
                    raise InvalidStateError("fold settlement must have one eligible player")
                winners = eligible
            else:
                best_score = max(player_scores[name] for name in eligible)
                winners = [
                    name for name in eligible if player_scores[name] == best_score
                ]

            winners = self._names_left_of_button(winners)
            share, remainder = divmod(pot["amount"], len(winners))
            payouts = {
                winner: share + (1 if index < remainder else 0)
                for index, winner in enumerate(winners)
            }
            pot["winners"] = winners
            pot["payouts"] = payouts

    def _emit_or_defer(self, event_type, deferred_events, **fields):
        if deferred_events is None:
            self.append_event(event_type, **fields)
        else:
            deferred_events.append((event_type, copy.deepcopy(fields)))

    def _settle_contributions(
        self, *, eligible_names, finish_reason, player_scores=None,
        deferred_events=None,
    ):
        players = self.state["players"]
        invested = {
            player["name"]: player["total_bet_in_hand"] for player in players
        }
        for name, amount in invested.items():
            self._require_integer(amount, f"contribution for {name}")
            if amount < 0:
                raise InvalidStateError(f"negative contribution for {name}")

        total_invested = sum(invested.values())
        if self.pot_total() != total_invested:
            raise InvalidStateError("pot total does not match player contributions")

        uncalled_returns, contested = self._remove_uncalled_excess(invested)
        side_pots = self.build_side_pots(contested, eligible_names)
        self._allocate_side_pots(side_pots, player_scores=player_scores)

        gross_payouts = {player["name"]: 0 for player in players}
        for name, amount in uncalled_returns.items():
            gross_payouts[name] += amount
        for pot in side_pots:
            for name, amount in pot["payouts"].items():
                gross_payouts[name] += amount

        if sum(gross_payouts.values()) != total_invested:
            raise AssertionError("gross payouts must equal all contributions")

        winners = []
        for pot in side_pots:
            for name in pot["winners"]:
                if name not in winners:
                    winners.append(name)
        result = {
            "gross_payouts": gross_payouts,
            "invested": invested,
            "uncalled_returns": uncalled_returns,
            "net_results": {
                name: gross_payouts[name] - amount
                for name, amount in invested.items()
            },
            "side_pots": side_pots,
            "winners": winners,
        }

        # Consolidating unsettled street bets into pot keeps settlement events
        # auditable against one decreasing pot total.
        for player in players:
            player["current_bet"] = 0
        self.state["pot"] = total_invested

        for name in self._names_left_of_button(uncalled_returns):
            amount = uncalled_returns[name]
            player = self.player_by_name(name)
            player["chips"] += amount
            self.state["pot"] -= amount
            self._emit_or_defer(
                "uncalled_return", deferred_events,
                player=name,
                amount=amount,
                stack_after=player["chips"],
                pot_total=self.state["pot"],
            )

        if finish_reason == "showdown":
            for name in self._names_left_of_button(eligible_names):
                score = player_scores[name]
                player = self.player_by_name(name)
                self._emit_or_defer(
                    "showdown_player", deferred_events,
                    player=name,
                    hole_cards=list(player["hole_cards"]),
                    hand_rank_name=get_hand_rank_name(score[0]),
                    score_repr=str(score),
                    gross_payout=result["gross_payouts"][name],
                    invested=result["invested"][name],
                    uncalled_return=result["uncalled_returns"].get(name, 0),
                    net_result=result["net_results"][name],
                )

        for pot in side_pots:
            for name, amount in pot["payouts"].items():
                player = self.player_by_name(name)
                player["chips"] += amount
                self.state["pot"] -= amount
                self._emit_or_defer(
                    "pot_award", deferred_events,
                    player=name,
                    amount=amount,
                    stack_after=player["chips"],
                    pot_total=self.state["pot"],
                )

        if self.state["pot"] != 0:
            raise AssertionError("settlement did not award the full pot")

        self.state["round"] = "finished"
        self.state["current_player"] = -1
        self.state["finish_reason"] = finish_reason
        for field, value in result.items():
            self.state[field] = copy.deepcopy(value)
        self._emit_or_defer(
            "hand_finished", deferred_events,
            winners=winners,
            pot_total=0,
            end_stacks={player["name"]: player["chips"] for player in players},
        )
        return result

    def execute_showdown(self, deferred_events=None):
        players = self.state["players"]
        community = self.state["community_cards"]
        active_players = [
            player for player in players
            if not player["folded"] and not player["eliminated"]
        ]
        player_scores = {
            player["name"]: evaluate_7_card_hand(player["hole_cards"], community)
            for player in active_players
        }
        result = self._settle_contributions(
            eligible_names=[player["name"] for player in active_players],
            finish_reason="showdown",
            player_scores=player_scores,
            deferred_events=deferred_events,
        )

        showdown_snapshot = [
            {
                "name": player["name"],
                "hole_cards": list(player["hole_cards"]),
                "hand_rank_name": get_hand_rank_name(player_scores[player["name"]][0]),
                "won_chips": result["gross_payouts"][player["name"]],
                "score_repr": str(player_scores[player["name"]]),
            }
            for player in active_players
        ]
        self.state["showdown_snapshot"] = copy.deepcopy(showdown_snapshot)
        self.state["showdown_results"] = copy.deepcopy(showdown_snapshot)
        self.state["last_action_desc"] = (
            f"Showdown completed. Winners: {', '.join(result['winners'])}."
        )
        if deferred_events is None:
            self._update_npc_memories_for_completed_hand()
        return result

def main():
    engine = PokerEngine()
    cmd = sys.argv[1] if len(sys.argv) >= 2 else None
    debug = has_unconsumed_cli_flag(sys.argv, "--debug") if cmd else False
    player = None

    try:
        if cmd != "init":
            engine.load_state()
        if cmd is None:
            raise CommandError(
                "Usage: poker_engine.py [init | action | next_hand | show] ..."
            )

        if cmd == "init":
            # --players <names_comma_separated>
            players_str = "You,Alex,Jamie,Taylor,Morgan,Casey"
            if "--players" in sys.argv:
                idx = sys.argv.index("--players")
                players_str = sys.argv[idx + 1]
            player_names = [p.strip() for p in players_str.split(",")]
            rng_seed = None
            if "--seed" in sys.argv:
                try:
                    rng_seed = int(sys.argv[sys.argv.index("--seed") + 1])
                except (IndexError, ValueError) as error:
                    raise CommandError("--seed must be an integer") from error
            engine.init_game(player_names, rng_seed=rng_seed)
            engine.print_state_json(debug=debug)
            
        elif cmd == "action":
            # --player <name> --type <fold/check/call/raise> [--amount <amount>]
            action_type = None
            amount = 0
            
            if "--player" in sys.argv:
                player = sys.argv[sys.argv.index("--player") + 1]
            if "--type" in sys.argv:
                action_type = sys.argv[sys.argv.index("--type") + 1]
            if "--amount" in sys.argv:
                try:
                    amount = int(sys.argv[sys.argv.index("--amount") + 1])
                except (IndexError, ValueError) as error:
                    raise CommandError("--amount must be an integer") from error
                
            if not player or not action_type:
                raise CommandError("--player and --type are required for action.")

            result = engine.try_action(player, action_type, amount)
            if not result["ok"]:
                print(json.dumps(result, ensure_ascii=False))
                return 1
            
            # If the round advanced to finished (or showdown) during process_action, 
            # the state will show the showdown results.
            engine.print_state_json(debug=debug)
            
        elif cmd == "next_hand":
            engine.start_next_hand()
            engine.print_state_json(debug=debug)
            
        elif cmd == "show":
            engine.print_state_json(debug=debug)
            
        else:
            raise CommandError(f"Unknown command: {cmd}")
            
    except Exception as e:
        result = engine.error_result(e)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
