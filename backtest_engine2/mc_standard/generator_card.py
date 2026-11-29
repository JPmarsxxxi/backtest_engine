"""A generator's card: what it is, what it keeps, what it breaks.

A new generator needs only a card to be accepted by these checks. Nothing here looks
at how the generator works, so path models and pricing processes plug in unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .failures import CheckFailure

MEASURES = ("real_world", "risk_neutral")


@dataclass(frozen=True)
class GeneratorCard:
    name: str
    measure: str
    time_step: str
    discretization: str
    keeps: str
    breaks: str
    known_bias: str
    learning_window: tuple[str, str] | None

    def __post_init__(self) -> None:
        for field in ("name", "time_step", "discretization", "keeps", "breaks", "known_bias"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise CheckFailure("A1", f"Generator card field {field} is blank.", value,
                                   "plain text; 'none known' is allowed for known_bias")
        if self.measure not in MEASURES:
            raise CheckFailure("O10", "Generator must declare its probability measure.",
                               self.measure, MEASURES)
        if self.learning_window is not None:
            window = tuple(self.learning_window)
            if len(window) != 2:
                raise CheckFailure("A1", "Learning window must be [start, end].", window,
                                   "two ISO dates, or null if the generator learnt nothing")
            object.__setattr__(self, "learning_window", window)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["learning_window"] = list(self.learning_window) if self.learning_window else None
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "GeneratorCard":
        expected = set(cls.__dataclass_fields__)
        if not isinstance(data, dict) or set(data) != expected:
            found = sorted(data) if isinstance(data, dict) else data
            raise CheckFailure("A1", "Generator card has missing or unknown fields.", found,
                               sorted(expected))
        return cls(**data)
