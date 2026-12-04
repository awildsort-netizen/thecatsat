"""The heap is the situation computation moves through.

Entities carry identity, provenance, locality tags and recency. A heap is one
conversation-scoped medium; nothing here is global. Values are treated as
immutable; `update` supersedes an entity while keeping its lineage visible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")

STOP = frozenset(
    "a an the and or but of to in on for with is are was were be been it its "
    "this that what which who how do does did i you we they me my your".split()
)


def terms(text: str) -> frozenset[str]:
    """Lowercased alphanumeric terms, splitting camelCase and snake_case."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    return frozenset(w for w in _WORD.findall(spaced.lower()) if w not in STOP)


def fingerprint(value: Any, limit: int = 64) -> tuple:
    """Stable structural digest used for no-new-information detection."""
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__,
                tuple((f.name, fingerprint(getattr(value, f.name), limit))
                      for f in fields(value)))
    if isinstance(value, dict):
        items = list(value.items())[:limit]
        return ("dict", len(value),
                tuple(sorted((repr(k), fingerprint(v, limit)) for k, v in items)))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, len(value),
                tuple(fingerprint(v, limit) for v in value[:limit]))
    if isinstance(value, (set, frozenset)):
        return ("set", len(value),
                tuple(sorted(repr(v) for v in list(value)[:limit])))
    return (type(value).__name__, repr(value)[:400])


@dataclass(frozen=True)
class Entity:
    """A value present in the situation, with identity and provenance."""
    ident: int
    value: Any
    role: str                    # name under which it arrived
    tick: int                    # birth time within its heap
    parents: tuple[int, ...]     # idents of the entities it derived from
    producer: str | None         # capability (or source) that made it
    regions: frozenset[str]      # inherited locality tags

    def term_set(self) -> frozenset[str]:
        own = terms(self.role)
        value = self.value
        if isinstance(value, str):
            own |= terms(value)
        elif is_dataclass(value) and not isinstance(value, type):
            # Short string fields and elements carry an object's meaning into
            # the geometry; long bodies stay out of the weather.
            for f in fields(value):
                member = getattr(value, f.name)
                if isinstance(member, str) and len(member) <= 120:
                    own |= terms(member)
                elif isinstance(member, (tuple, list)):
                    for item in list(member)[:24]:
                        if isinstance(item, str) and len(item) <= 40:
                            own |= terms(item)
        return own


class Heap:
    """One scoped execution medium. Conversations get separate heaps."""

    def __init__(self, scope: str = "heap"):
        self.scope = scope
        self._entities: list[Entity] = []
        self._superseded: set[int] = set()
        self._tick = 0
        self._digest_of: dict[int, tuple] = {}
        self._live_digests: dict[tuple, int] = {}

    def __len__(self) -> int:
        return len(self.live())

    @property
    def tick(self) -> int:
        return self._tick

    def advance(self) -> int:
        self._tick += 1
        return self._tick

    def add(self, value: Any, role: str = "", *, regions=(), parents=(),
            producer: str | None = None) -> Entity:
        entity = Entity(len(self._entities), value, role or type(value).__name__,
                        self._tick, tuple(parents), producer, frozenset(regions))
        self._entities.append(entity)
        digest = (type(value).__name__, fingerprint(value))
        self._digest_of[entity.ident] = digest
        self._live_digests[digest] = self._live_digests.get(digest, 0) + 1
        return entity

    def derive(self, value: Any, role: str, parents: tuple[Entity, ...],
               producer: str, extra: tuple[str, ...] = ()) -> Entity:
        """Products inherit the locality of their inputs and their maker."""
        regions = frozenset(extra)
        for parent in parents:
            regions |= parent.regions
        return self.add(value, role, regions=regions,
                        parents=tuple(p.ident for p in parents), producer=producer)

    def update(self, old: Entity, value: Any) -> Entity:
        """Supersede an entity, keeping its role, locality and lineage."""
        self.retire(old)
        return self.add(value, old.role, regions=old.regions,
                        parents=(old.ident,), producer="update")

    def retire(self, entity: Entity) -> None:
        """Remove an entity from the live situation; lineage stays visible."""
        if entity.ident in self._superseded:
            return
        self._superseded.add(entity.ident)
        digest = self._digest_of[entity.ident]
        remaining = self._live_digests.get(digest, 0) - 1
        if remaining > 0:
            self._live_digests[digest] = remaining
        else:
            self._live_digests.pop(digest, None)

    def live(self) -> tuple[Entity, ...]:
        return tuple(e for e in self._entities if e.ident not in self._superseded)

    def get(self, ident: int) -> Entity:
        return self._entities[ident]

    def knows(self, value: Any) -> bool:
        """Would adding this value tell the live situation anything new?"""
        digest = (type(value).__name__, fingerprint(value))
        return self._live_digests.get(digest, 0) > 0

    def ancestry(self, entity: Entity, depth: int = 12) -> tuple[Entity, ...]:
        seen, queue, out = set(), [entity], []
        while queue and len(out) < depth * 4:
            current = queue.pop(0)
            if current.ident in seen:
                continue
            seen.add(current.ident)
            out.append(current)
            queue.extend(self._entities[i] for i in current.parents)
        return tuple(out)

    def focus_terms(self, recent: int = 5) -> frozenset[str]:
        """Changing weather: terms of the most recently arrived entities."""
        newest = sorted(self.live(), key=lambda e: (e.tick, e.ident))[-recent:]
        out: frozenset[str] = frozenset()
        for entity in newest:
            out |= entity.term_set()
        return out

    def focus_regions(self, recent: int = 4) -> frozenset[str]:
        newest = sorted(self.live(), key=lambda e: (e.tick, e.ident))[-recent:]
        out: frozenset[str] = frozenset()
        for entity in newest:
            out |= entity.regions
        return out
