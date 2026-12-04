"""What the machine has learned: language material and navigation credit.

The model stores evidence, not routes: transition counts, prompt→response
token affinities, taught exchanges, and credit that reshapes how the composer
weighs capabilities and roles. It is plain data, serializable as JSON.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Model:
    seed: int = 7
    starts: dict[str, int] = field(default_factory=dict)
    transitions: dict[str, dict[str, int]] = field(default_factory=dict)
    affinity: dict[str, dict[str, int]] = field(default_factory=dict)
    lessons: list[list[str]] = field(default_factory=list)  # [user, assistant]
    credit: dict[str, float] = field(default_factory=dict)
    trained_rows: int = 0
    version: int = 1

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.__dict__, ensure_ascii=False,
                                     sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items()
                      if k in cls.__dataclass_fields__})
