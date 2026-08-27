from dataclasses import asdict, dataclass
import math
import random


_SCALAR_FIELDS = (
    "preflop_initiative",
    "preflop_reraise",
    "preflop_calling",
    "position_sensitivity",
    "postflop_initiative",
    "delayed_action",
    "weak_hand_pressure",
    "draw_aggression",
    "pressure_resistance",
    "stack_pressure",
    "adaptation_rate",
    "volatility",
)

_PROFILE_CENTERS = (
    {
        "preflop_initiative": 0.78, "preflop_reraise": 0.66,
        "preflop_calling": 0.34, "position_sensitivity": 0.72,
        "postflop_initiative": 0.70, "delayed_action": 0.25,
        "weak_hand_pressure": 0.52, "draw_aggression": 0.68,
        "pressure_resistance": 0.44, "stack_pressure": 0.66,
        "adaptation_rate": 0.46, "volatility": 0.55,
        "size_preference": (0.18, 0.49, 0.33),
    },
    {
        "preflop_initiative": 0.34, "preflop_reraise": 0.38,
        "preflop_calling": 0.66, "position_sensitivity": 0.46,
        "postflop_initiative": 0.37, "delayed_action": 0.42,
        "weak_hand_pressure": 0.22, "draw_aggression": 0.40,
        "pressure_resistance": 0.84, "stack_pressure": 0.34,
        "adaptation_rate": 0.62, "volatility": 0.25,
        "size_preference": (0.47, 0.39, 0.14),
    },
    {
        "preflop_initiative": 0.53, "preflop_reraise": 0.49,
        "preflop_calling": 0.48, "position_sensitivity": 0.62,
        "postflop_initiative": 0.62, "delayed_action": 0.82,
        "weak_hand_pressure": 0.38, "draw_aggression": 0.56,
        "pressure_resistance": 0.60, "stack_pressure": 0.51,
        "adaptation_rate": 0.70, "volatility": 0.42,
        "size_preference": (0.29, 0.46, 0.25),
    },
    {
        "preflop_initiative": 0.66, "preflop_reraise": 0.72,
        "preflop_calling": 0.42, "position_sensitivity": 0.38,
        "postflop_initiative": 0.64, "delayed_action": 0.46,
        "weak_hand_pressure": 0.72, "draw_aggression": 0.74,
        "pressure_resistance": 0.48, "stack_pressure": 0.76,
        "adaptation_rate": 0.36, "volatility": 0.86,
        "size_preference": (0.12, 0.31, 0.57),
    },
)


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
        return [data[field] for field in _SCALAR_FIELDS]


def profile_distance(left, right):
    return math.sqrt(sum(
        (left_value - right_value) ** 2
        for left_value, right_value in zip(left.scalar_values(), right.scalar_values())
    ))


def _clamp(value):
    return max(0.0, min(1.0, value))


def _normalized_sizes(values):
    positive = [max(0.001, value) for value in values]
    total = sum(positive)
    return tuple(value / total for value in positive)


def _candidate(center, rng):
    scalar_values = {
        field: _clamp(center[field] + rng.uniform(-0.075, 0.075))
        for field in _SCALAR_FIELDS
    }
    return NPCProfile(
        **scalar_values,
        size_preference=_normalized_sizes(
            value + rng.uniform(-0.06, 0.06)
            for value in center["size_preference"]
        ),
    )


def generate_profiles(names, seed):
    """Return reproducible, separated hidden profiles keyed by NPC name."""
    rng = random.Random(seed)
    profiles = {}
    for name in names:
        for _attempt in range(100):
            candidate = _candidate(rng.choice(_PROFILE_CENTERS), rng)
            if all(profile_distance(candidate, prior) >= 0.20 for prior in profiles.values()):
                profiles[name] = candidate
                break
        else:
            raise ValueError("could not generate distinct NPC profiles")
    return profiles
