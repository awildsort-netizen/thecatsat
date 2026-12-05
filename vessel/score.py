"""Scoring gives the heap its geometry.

`proximity(entity, parameter, annotation, capability, context)` is contextual,
directional and asymmetric: the same entity may be near one parameter and far
from another. Each component is an ordinary function that turns the tokens of
that prospective binding into a number. Any public function with a compatible
signature, living in a module the heap has already reached, joins the score.
Its name is the part a trace can cite. No single signal is a rigid rule.
"""
from __future__ import annotations

import inspect
import sys
import types
from dataclasses import dataclass, field, is_dataclass
from functools import lru_cache
from typing import Any, Union, get_args, get_origin, get_type_hints

from .heap import Entity, Heap, compatible, terms

_builtin = type

# Names a measure may ask for. A function is a measure when it returns a
# float and every parameter is one of these: the binding can fill them
# without another search.
SUPPLY = frozenset({
    "entity",       # Entity being considered
    "ctx",          # Context: heap, focus, credit
    "parameter",    # str, the parameter name
    "tokens",       # frozenset[str], terms in focus
    "body",         # frozenset[str], terms the capability's body uses
    "capability",   # str, the capability name
    "annotation",   # the type the parameter asked for
})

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
    _measure_key: tuple = ()
    _measures: tuple = ()

    @classmethod
    def of(cls, heap: Heap, credit: dict[str, float] | None = None) -> "Context":
        return cls(heap, dict(credit or {}), heap.focus_terms(), heap.focus_regions())

    def refresh(self) -> None:
        self.focus = self.heap.focus_terms()
        self.focus_regions = self.heap.focus_regions()
        self._measure_key = ()
        self._measures = ()

    def measures(self, *extra: str):
        """Measures visible from this heap, plus any module a caller names."""
        names = [__name__]
        for entity in self.heap.live():
            module = _builtin(entity.value).__module__
            if module and module != "builtins":
                names.append(module)
        names.extend(extra)
        key = tuple(dict.fromkeys(names))
        if key != self._measure_key:
            self._measure_key = key
            self._measures = _load_measures(key)
        return self._measures


def unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Return (core annotation, allows None)."""
    if get_origin(annotation) in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not _builtin(None)]
        allows_none = len(args) < len(get_args(annotation))
        if len(args) == 1:
            return args[0], allows_none
        return Union[tuple(args)], allows_none  # type: ignore[valid-type]
    return annotation, False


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
                   if a is not _builtin(None))
    try:
        return issubclass(produced, wanted)
    except TypeError:
        return False


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _freshness(entity: Entity, ctx: Context) -> float:
    return 1.0 / (1.0 + max(0, ctx.heap.tick - entity.tick))


def type(entity: Entity, annotation: Any) -> float:
    """Structural compatibility. The builtin is not used: this function's
    name would shadow it."""
    kind = entity.value.__class__
    exact = compatible(entity.value, annotation) and (
        kind is annotation or is_dataclass(entity.value))
    return 1.0 if exact else 0.6


def name(entity: Entity, parameter: str, annotation: Any) -> float:
    """Agreement between the parameter's words and the entity's words."""
    asked = terms(parameter) | terms(getattr(annotation, "__name__", ""))
    return overlap(asked, entity.term_set())


def body(entity: Entity, body: frozenset[str]) -> float:
    """Agreement with the words the capability's body actually uses."""
    return overlap(body, entity.term_set())


def focus(entity: Entity, tokens: frozenset[str]) -> float:
    """Agreement with the terms currently in focus."""
    return overlap(entity.term_set(), tokens)


def region(entity: Entity, ctx: Context) -> float:
    """Shared locality with the regions in focus."""
    return overlap(entity.regions, ctx.focus_regions)


def kin(entity: Entity) -> float:
    """Provenance: a produced entity is nearer than one with no maker."""
    return 1.0 if entity.producer else 0.0


def recency(entity: Entity, ctx: Context) -> float:
    """How newly the entity arrived."""
    return _freshness(entity, ctx)


def credit(entity: Entity, ctx: Context, parameter: str, capability: str) -> float:
    """Learned affinity for this role in this parameter. Succession credit
    fades with age: what comes next is about the frontier."""
    freshness = _freshness(entity, ctx)
    return (ctx.credit.get(f"{capability}:{parameter}={entity.role}", 0.0)
            + freshness * ctx.credit.get(
                f"{capability}:{parameter}<{entity.producer}", 0.0)
            + 0.5 * ctx.credit.get(f"role={entity.role}", 0.0))


def measure_signature(hints: dict, names: tuple[str, ...]) -> bool:
    """True when a function returns a float and asks only for supply names."""
    return (hints.get("return") is float and bool(names)
            and all(name in SUPPLY for name in names))


def _accepts(annotation: Any, value: Any) -> bool:
    if annotation in (Any, object):
        return True
    origin = get_origin(annotation)
    if annotation is frozenset or origin is frozenset:
        return isinstance(value, frozenset)
    return compatible(value, annotation)


@dataclass(frozen=True)
class _Measure:
    name: str
    fn: Any
    params: tuple[str, ...]
    hints: dict


@lru_cache(maxsize=64)
def _load_measures(modules: tuple[str, ...]) -> tuple[_Measure, ...]:
    found: list[_Measure] = []
    for module_name in modules:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for fname, obj in vars(module).items():
            if fname.startswith("_") or not callable(obj):
                continue
            if getattr(obj, "__module__", None) != module.__name__:
                continue
            try:
                hints = get_type_hints(obj)
                params = tuple(inspect.signature(obj).parameters)
            except (TypeError, ValueError):
                continue
            if not measure_signature(hints, params):
                continue
            found.append(_Measure(fname, obj, params, hints))
    return tuple(found)


def _apply(measure: _Measure, supply: dict) -> float | None:
    args = []
    for name in measure.params:
        if name not in supply or not _accepts(measure.hints[name], supply[name]):
            return None
        args.append(supply[name])
    try:
        result = measure.fn(*args)
    except Exception:
        return None
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        return None
    return float(result)


def proximity(entity: Entity, parameter: str, annotation: Any,
              capability, ctx: Context) -> Score:
    """How near this entity is to this prospective interaction.

    The number is the sum of every compatible measure in reach. Adding a
    function with a supply signature is enough to add a component."""
    fn = getattr(capability, "fn", None)
    extra = tuple(m for m in (getattr(fn, "__module__", None),) if m)
    supply = {
        "entity": entity,
        "ctx": ctx,
        "parameter": parameter,
        "tokens": ctx.focus,
        "body": getattr(capability, "body_terms", frozenset()),
        "capability": getattr(capability, "name", str(capability)),
        "annotation": annotation,
    }
    parts = []
    for measure in ctx.measures(*extra):
        value = _apply(measure, supply)
        if value is not None:
            parts.append((measure.name, value))
    return Score(tuple(parts))


def absence(parameter: str) -> Score:
    """The score of binding an optional parameter to None: allowed, but a
    present compatible value normally outweighs it. General evidence, not a
    special case per call site."""
    return Score((("type", 0.2), ("penalty", -0.6)))
