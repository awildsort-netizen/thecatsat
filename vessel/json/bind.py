"""Structural binding: an ordinary signature is the observation request.

A caller declares a local dataclass and writes an ordinary function over it.
Nothing is registered and no adapter is written: `fulfill` places the
requested shape on the heap as an explicit artifact, and the composer
discovers the rest — reading a document, matching JSON objects against the
shape, projecting the suitable ones into instances. Extra JSON fields may be
ignored by a permitted projection; missing required fields and unconvertible
types make a candidate unsuitable, with the reason preserved; unknown or
ambiguous fields never silently become null, because null is a known value
and absence is not. Nested requested structures are constructed by the same
structural rules where the evidence permits.

A singular request with several suitable objects stays honest: context may
justify a choice, and otherwise the ambiguity is reported, never resolved by
an arbitrary pick.
"""
from __future__ import annotations

import inspect
from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Any, get_args, get_origin, get_type_hints

from ..compose import Budget, Missing, compose
from ..heap import Heap, terms
from ..lang import Tokens
from .read import Json
from .seam import Fragment, _boundary, _pairs
from ..score import overlap, unwrap_optional


class Ambiguous(Missing):
    """Several objects satisfy a singular request and nothing justifies a
    choice; the honest outcome is the ambiguity itself."""


@dataclass(frozen=True)
class Shape:
    """A requested local structure, made explicit on the heap: field names,
    annotations, and which fields the structure actually requires."""
    kind: type
    fields: tuple
    origin: str = "request"

    @classmethod
    def of(cls, kind: type, origin: str = "request") -> "Shape":
        hints = get_type_hints(kind)
        specs = tuple(
            (f.name, hints.get(f.name, object),
             f.default is MISSING and f.default_factory is MISSING)
            for f in fields(kind))
        return cls(kind, specs, origin)


@dataclass(frozen=True)
class Candidates:
    """JSON objects weighed against a shape: the suitable ones prepared for
    projection, the unsuitable ones kept with their reasons."""
    kind: type
    ready: tuple       # tuples of prepared (field, value) pairs, in order
    rejected: tuple    # (preview, reason) for every unsuitable record
    origin: str


def _fit(value, annotation):
    """("ok", converted) when a JSON value legitimately satisfies an
    annotation, else None. Booleans are not numbers, int may widen to float,
    strings stay strings; nothing else is manufactured."""
    core, allows_none = unwrap_optional(annotation)
    if value is None:
        # JSON null is a known value; only an explicitly optional field
        # may hold it.
        return ("ok", None) if allows_none else None
    if is_dataclass(core) and isinstance(core, type):
        if not isinstance(value, dict):
            return None
        prepared, _ = _suit(value, Shape.of(core))
        if prepared is None:
            return None
        try:
            return ("ok", core(**dict(prepared)))
        except Exception:
            return None
    origin = get_origin(core)
    if origin in (list, tuple):
        if not isinstance(value, list):
            return None
        args = [a for a in get_args(core) if a is not Ellipsis]
        if not args:
            return ("ok", list(value) if origin is list else tuple(value))
        out = []
        for member in value:
            got = _fit(member, args[0])
            if got is None:
                return None
            out.append(got[1])
        return ("ok", out if origin is list else tuple(out))
    if core is bool:
        return ("ok", value) if isinstance(value, bool) else None
    if core is int:
        return (("ok", value) if isinstance(value, int)
                and not isinstance(value, bool) else None)
    if core is float:
        return (("ok", float(value)) if isinstance(value, (int, float))
                and not isinstance(value, bool) else None)
    if core is str:
        return ("ok", value) if isinstance(value, str) else None
    if core in (object, Any):
        return ("ok", value)
    return None


def _suit(record: dict, shape: Shape):
    """(prepared_pairs, None) when the record satisfies the shape, else
    (None, reason). Extra fields are ignored; missing required fields and
    wrong types are unsuitable, never silently defaulted."""
    prepared = []
    for name, annotation, required in shape.fields:
        if name not in record:
            if required:
                return None, f"missing required field {name!r}"
            continue
        got = _fit(record[name], annotation)
        if got is None:
            return None, f"field {name!r} does not fit {annotation}"
        prepared.append((name, got[1]))
    return tuple(prepared), None


def _weigh(records, shape: Shape, origin: str) -> Candidates | None:
    ready, rejected = [], []
    for record in records:
        prepared, reason = _suit(record, shape)
        if prepared is not None:
            ready.append(prepared)
        else:
            rejected.append((repr(record)[:80], reason))
    if not ready and not rejected:
        return None
    return Candidates(shape.kind, tuple(ready), tuple(rejected), origin)


def _records(value) -> list:
    """Every JSON object in the tree, in document order."""
    out: list = []

    def walk(v):
        if isinstance(v, dict):
            out.append(v)
            for member in v.values():
                walk(member)
        elif isinstance(v, list):
            for member in v:
                walk(member)

    walk(value)
    return out


def match_shape(json: Json, shape: Shape) -> Candidates | None:
    """Recognize the structural correspondence between a parsed document's
    objects and a requested shape."""
    return _weigh(_records(json.value), shape, json.origin)


def match_fragment(fragment: Fragment, shape: Shape) -> Candidates | None:
    """A local consumer that only needs fields available in a fragment does
    not force a complete document join: locally complete objects are weighed
    directly."""
    reading = next((r for r in fragment.readings
                    if r.hypothesis == "outside"), None)
    if reading is None:
        return None
    seen: list = []
    found: list = []
    values, _, _ = _boundary(reading.tokens)
    for value, _, _ in values:
        for record in _records(value):
            if not any(record is s for s in seen):
                seen.append(record)
                found.append(record)
    for _, value, _, _ in _pairs(reading.tokens):
        for record in _records(value):
            if not any(record is s for s in seen):
                seen.append(record)
                found.append(record)
    if not found:
        return None
    return _weigh(found, shape, fragment.origin)


def project(found: Candidates) -> list | None:
    """Project every suitable record into the requested structure. The
    instances fan out onto the heap individually, in document order."""
    if not found.ready:
        return None
    try:
        return [found.kind(**dict(prepared)) for prepared in found.ready]
    except Exception:
        return None


# ----------------------------------------------------------------- fulfill

def _ensure_shape(heap: Heap, kind: type) -> None:
    if not any(isinstance(e.value, Shape) and e.value.kind is kind
               for e in heap.live()):
        heap.add(Shape.of(kind), "shape")


def _face_request(heap: Heap, kind: type) -> None:
    """A world file is entered when the request faces it. Field names are
    that facing when the caller did not already supply tokens."""
    if any(isinstance(e.value, Tokens) for e in heap.live()):
        return
    words: set[str] = set(terms(getattr(kind, "__name__", "")))
    if is_dataclass(kind):
        for field in fields(kind):
            words |= terms(field.name)
    if words:
        heap.add(Tokens(tuple(sorted(words)), "request"), "tokens")


def _gathered(heap: Heap, kind: type) -> list:
    """Projected instances in arrival (document) order."""
    return [e.value for e in sorted(
        (e for e in heap.live() if type(e.value) is kind),
        key=lambda e: e.ident)]


def _instance_terms(value) -> frozenset:
    out: frozenset = frozenset()
    for f in fields(value):
        out |= terms(str(getattr(value, f.name)))
    return out


def fulfill(fn, heap: Heap, *, hint: str | None = None,
            credit: dict | None = None, budget: Budget | None = None):
    """Call an ordinary function, letting the composer satisfy its signature
    from the heap. A list-of-dataclass parameter gathers every suitable
    projection in document order; a singular dataclass parameter must be
    unambiguous, or justified by the hint, or it is honestly Ambiguous."""
    hints = get_type_hints(fn)
    bound = {}
    for name in inspect.signature(fn).parameters:
        annotation = hints.get(name)
        if annotation is None:
            raise TypeError(f"parameter {name!r} of {fn.__name__} is not"
                            " annotated; the signature is the request")
        core, _ = unwrap_optional(annotation)
        origin = get_origin(core)
        args = [a for a in get_args(core) if a is not Ellipsis]
        element = (args[0] if origin in (list, tuple) and args
                   and is_dataclass(args[0]) and isinstance(args[0], type)
                   else None)
        if element is not None:
            _ensure_shape(heap, element)
            _face_request(heap, element)
            compose(element, heap, credit=credit,
                    budget=budget or Budget(calls=1024, patience=8))
            members = _gathered(heap, element)
            bound[name] = members if origin is list else tuple(members)
        elif is_dataclass(core) and isinstance(core, type):
            _ensure_shape(heap, core)
            _face_request(heap, core)
            outcome = compose(core, heap, credit=credit,
                              budget=budget or Budget(calls=1024, patience=8))
            distinct: list = []
            for member in _gathered(heap, core):
                if member not in distinct:
                    distinct.append(member)
            if len(distinct) == 1:
                bound[name] = distinct[0]
            else:
                chosen = _justified(distinct, hint)
                if chosen is None:
                    raise Ambiguous(
                        f"{len(distinct)} objects satisfy {core.__name__}"
                        f" and nothing justifies a choice: "
                        + "; ".join(repr(m) for m in distinct[:4]),
                        outcome.trace)
                bound[name] = chosen
        else:
            bound[name] = compose(core, heap, credit=credit,
                                  budget=budget or Budget(calls=1024,
                                                          patience=8)).value
    return fn(**bound)


def _justified(candidates: list, hint: str | None):
    """A unique best overlap with the hint justifies a choice; a tie or an
    absent hint does not."""
    if not hint:
        return None
    asked = terms(hint)
    scored = sorted(((overlap(asked, _instance_terms(c)), i)
                     for i, c in enumerate(candidates)), reverse=True)
    if scored[0][0] <= 0 or (len(scored) > 1
                             and scored[0][0] == scored[1][0]):
        return None
    return candidates[scored[0][1]]
