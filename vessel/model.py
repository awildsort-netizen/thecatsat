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
    # Files opened during a conversation. gathered* is the language of those
    # files only, so an unanticipated reply is not drowned by the prior.
    noticed: tuple[str, ...] = ()
    gathered: dict[str, int] = field(default_factory=dict)
    gathered_transitions: dict[str, dict[str, int]] = field(default_factory=dict)
    seen: list[str] = field(default_factory=list)

    def branch(self) -> "Model":
        """A successor that carries the same evidence without sharing it."""
        return Model(
            seed=self.seed,
            starts={k: v for k, v in self.starts.items()},
            transitions={k: dict(v) for k, v in self.transitions.items()},
            affinity={k: dict(v) for k, v in self.affinity.items()},
            lessons=[list(pair) for pair in self.lessons],
            credit=dict(self.credit),
            trained_rows=self.trained_rows,
            version=self.version,
            noticed=tuple(self.noticed),
            gathered={k: v for k, v in self.gathered.items()},
            gathered_transitions={k: dict(v)
                                  for k, v in self.gathered_transitions.items()},
            seen=list(self.seen),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.__dict__, ensure_ascii=False,
                                     sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        noticed = data.get("noticed")
        if isinstance(noticed, list):
            data["noticed"] = tuple(noticed)
        return cls(**{k: v for k, v in data.items()
                      if k in cls.__dataclass_fields__})
