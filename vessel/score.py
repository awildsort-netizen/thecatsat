"""Scoring gives the heap its geometry.

`proximity(entity, parameter, annotation, capability, context)` is contextual,
directional and asymmetric: the same entity may be near one parameter and far
from another. Components are retained so a trace can say *why* something was
near. No single signal is a rigid rule; all of them are evidence.
"""
from __future__ import annotations

import types
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Union, get_args, get_origin

from .heap import Entity, Heap, terms

WEIGHTS = {
    "type": 1.0,      # structural compatibility (stable terrain)
    "name": 1.4,      # parameter/role agreement
    "body": 0.5,      # how the function's body actually uses names
    "focus": 1.0,     # conversational recency of meaning (weather)
    "region": 0.6,    # shared locality tags / definition locality
    "kin": 0.5,       # provenance: shared ancestry with the current focus
    "recency": 0.4,   # how newly arrived the entity is
    "credit": 1.2,    # learned affinity from examples and training
    "penalty": 1.0,   # e.g. binding an optional parameter to nothing
}


@dataclass(frozen=True)
class Score:
    """A number for guidance, components for explanation."""
    parts: tuple[tuple[str, float], ...]

    @property
    def total(self) -> float:
        return sum(WEIGHTS.get(k, 1.0) * v for k, v in self.parts)

    def as_dict(self) -> dict:
        return {"total": round(self.total, 4),
                "parts": {k: round(v, 4) for k, v in self.parts}}


@dataclass
class Context:
    """What the scorer can see of the current situation."""
    heap: Heap
    credit: dict[str, float] = field(default_factory=dict)
    focus: frozenset[str] = frozenset()
    focus_regions: frozenset[str] = frozenset()

    @classmethod
    def of(cls, heap: Heap, credit: dict[str, float] | None = None) -> "Context":
        return cls(heap, dict(credit or {}), heap.focus_terms(), heap.focus_regions())

    def refresh(self) -> None:
        self.focus = self.heap.focus_terms()
        self.focus_regions = self.heap.focus_regions()


def unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Return (core annotation, allows None)."""
    if get_origin(annotation) in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        allows_none = len(args) < len(get_args(annotation))
        if len(args) == 1:
            return args[0], allows_none
        return Union[tuple(args)], allows_none  # type: ignore[valid-type]
    return annotation, False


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


def provides(annotation: Any) -> tuple[Any, ...]:
    """A collection annotation also affords its element type: its members
    become entities when the product enters the heap."""
    out = [annotation]
    if get_origin(annotation) in (list, tuple, set):
        out.extend(a for a in get_args(annotation) if a is not Ellipsis)
    return tuple(out)


def type_fits(produced: Any, wanted: Any) -> bool:
    """Could a value of annotation `produced` satisfy annotation `wanted`?"""
    if wanted in (Any, object) or produced == wanted:
        return True
    if get_origin(wanted) in (Union, types.UnionType):
        return any(type_fits(produced, a) for a in get_args(wanted))
    if get_origin(produced) in (Union, types.UnionType):
        return any(type_fits(a, wanted) for a in get_args(produced)
                   if a is not type(None))
    try:
        return issubclass(produced, wanted)
    except TypeError:
        return False


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def proximity(entity: Entity, parameter: str, annotation: Any,
              capability, ctx: Context) -> Score:
    """How near this entity is to this prospective interaction."""
    param_terms = terms(parameter) | terms(getattr(annotation, "__name__", ""))
    entity_terms = entity.term_set()
    exact = compatible(entity.value, annotation) and (
        type(entity.value) is annotation or is_dataclass(entity.value))
    age = max(0, ctx.heap.tick - entity.tick)
    cap_name = getattr(capability, "name", str(capability))
    body_terms = getattr(capability, "body_terms", frozenset())
    credit = (ctx.credit.get(f"{cap_name}:{parameter}={entity.role}", 0.0)
              + ctx.credit.get(f"{cap_name}:{parameter}<{entity.producer}", 0.0)
              + 0.5 * ctx.credit.get(f"role={entity.role}", 0.0))
    parts = (
        ("type", 1.0 if exact else 0.6),
        ("name", overlap(param_terms, entity_terms)),
        ("body", overlap(body_terms, entity_terms)),
        ("focus", overlap(entity_terms, ctx.focus)),
        ("region", overlap(entity.regions, ctx.focus_regions)),
        ("kin", 1.0 if entity.producer else 0.0),
        ("recency", 1.0 / (1.0 + age)),
        ("credit", credit),
    )
    return Score(parts)


def absence(parameter: str) -> Score:
    """The score of binding an optional parameter to None: allowed, but a
    present compatible value normally outweighs it. General evidence, not a
    special case per call site."""
    return Score((("type", 0.2), ("penalty", -0.6)))
