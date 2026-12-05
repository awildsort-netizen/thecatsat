"""The heap is the situation computation moves through.

Entities carry identity, provenance, locality tags and recency. A heap is one
conversation-scoped medium; nothing here is global. Values are treated as
immutable; `update` supersedes an entity while keeping its lineage visible.

Locality is a data structure here, not just a score: entities live in
type-ordered neighborhoods so a capability can see its nearby candidates
without the heap ever being scanned whole.
"""
from __future__ import annotations

import re
import types
from dataclasses import dataclass, fields, is_dataclass
from functools import cached_property
from typing import Any, Union, get_args, get_origin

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
    if isinstance(value, str):
        # Long texts digest by identity-grade summary, never a full repr.
        return ("str", len(value), value[:80], hash(value))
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


def compatible(value: Any, annotation: Any) -> bool:
    if annotation in (Any, object):
        return True
    if annotation is None:
        annotation = type(None)
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return any(compatible(value, a) for a in get_args(annotation))
    if origin in (list, tuple, set):
        if not isinstance(value, origin):
            return False
        args = [a for a in get_args(annotation) if a is not Ellipsis]
        return all(compatible(v, args[0]) for v in value) if args else True
    try:
        # A bool is not a numeric configuration value merely because Python
        # makes it a subclass of int.
        return isinstance(value, annotation) and not (
            annotation in (int, float) and isinstance(value, bool))
    except TypeError:
        return False


def _kind_fits(kind: type, annotation: Any) -> bool | None:
    """Type-level fit for a whole neighborhood; None means ask per value."""
    if annotation in (Any, object):
        return True
    if annotation is None:
        annotation = type(None)
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        votes = [_kind_fits(kind, a) for a in get_args(annotation)]
        if any(v is True for v in votes):
            return True
        return None if any(v is None for v in votes) else False
    if origin in (list, tuple, set):
        if not issubclass(kind, origin):
            return False
        return None if get_args(annotation) else True
    try:
        if annotation in (int, float) and issubclass(kind, bool):
            return False
        return issubclass(kind, annotation)
    except TypeError:
        return None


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
        return self._terms

    @cached_property
    def _terms(self) -> frozenset[str]:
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
        self._neighborhoods: dict[type, list[Entity]] = {}
        self._region_neighborhoods: dict[str, dict[type, list[Entity]]] = {}
        self._fit: dict[tuple[type, Any], bool | None] = {}
        self._live_cache: tuple[Entity, ...] | None = None
        self._live_order: dict[int, Entity] = {}   # insertion-ordered, O(1) retire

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
        self._neighborhoods.setdefault(type(value), []).append(entity)
        for region in entity.regions:
            neighborhood = self._region_neighborhoods.setdefault(region, {})
            neighborhood.setdefault(type(value), []).append(entity)
        self._live_order[entity.ident] = entity
        self._live_cache = None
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
        self._live_order.pop(entity.ident, None)
        self._live_cache = None
        digest = self._digest_of[entity.ident]
        remaining = self._live_digests.get(digest, 0) - 1
        if remaining > 0:
            self._live_digests[digest] = remaining
        else:
            self._live_digests.pop(digest, None)

    def live(self) -> tuple[Entity, ...]:
        if self._live_cache is None:
            self._live_cache = tuple(self._live_order.values())
        return self._live_cache

    def recent(self, annotation: Any, k: int) -> list[Entity]:
        """The local horizon for one request: newest fitting entities, found
        through type neighborhoods rather than a scan of the whole heap."""
        return self._recent_from(self._neighborhoods, annotation, k)

    def _recent_from(self, neighborhoods: dict[type, list[Entity]],
                     annotation: Any, k: int) -> list[Entity]:
        if k <= 0:
            return []
        gathered: list[Entity] = []
        for kind, neighborhood in neighborhoods.items():
            key = (kind, annotation)
            try:
                decided = self._fit[key]
            except KeyError:
                decided = self._fit[key] = _kind_fits(kind, annotation)
            except TypeError:
                decided = _kind_fits(kind, annotation)
            if decided is False:
                continue
            taken = 0
            skipped = 0
            for entity in reversed(neighborhood):
                if entity.ident in self._superseded:
                    skipped += 1
                    continue
                if decided is None and not compatible(entity.value, annotation):
                    continue
                gathered.append(entity)
                taken += 1
                if taken >= k:
                    break
            if skipped > 64 and skipped * 2 > len(neighborhood):
                # Retired chain states crowd this neighborhood; compact so
                # later walks stay local to the living.
                neighborhoods[kind] = [e for e in neighborhood
                                       if e.ident not in self._superseded]
        gathered.sort(key=lambda e: e.ident, reverse=True)
        return gathered[:k]

    def nearby(self, annotation: Any, k: int,
               regions: frozenset[str]) -> list[Entity]:
        """Mix recent candidates with candidates from focused regions."""
        recent = self.recent(annotation, k)
        local: dict[int, Entity] = {}
        for region in regions:
            for entity in self._recent_from(
                    self._region_neighborhoods.get(region, {}), annotation, k):
                local[entity.ident] = entity
        nearby = sorted(local.values(), key=lambda e: e.ident, reverse=True)[:k]
        selected: list[Entity] = []
        seen: set[int] = set()
        for index in range(k):
            for candidates in (nearby, recent):
                if index < len(candidates):
                    entity = candidates[index]
                    if entity.ident not in seen:
                        selected.append(entity)
                        seen.add(entity.ident)
                        if len(selected) == k:
                            return selected
        return selected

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

    def _newest(self, recent: int) -> list[Entity]:
        """The most recently arrived live entities, without touching the
        rest of the heap: arrival order is identity order."""
        out: list[Entity] = []
        for entity in reversed(self._live_order.values()):
            out.append(entity)
            if len(out) >= recent:
                break
        return out

    def focus_terms(self, recent: int = 5) -> frozenset[str]:
        """Changing weather: terms of the most recently arrived entities."""
        out: frozenset[str] = frozenset()
        for entity in self._newest(recent):
            out |= entity.term_set()
        return out

    def focus_regions(self, recent: int = 4) -> frozenset[str]:
        out: frozenset[str] = frozenset()
        for entity in self._newest(recent):
            out |= entity.regions
        return out
