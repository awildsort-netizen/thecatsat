"""Writing as observation: serializing through the medium.

Reading constructs an internal value from an external serialized
observation; writing projects an internal value into one. No serializer
object walks the value and nothing here calls json.dumps: a ToWrite request
affords an Emit state on the heap, and each small capability consumes the
state and yields the next only when the top of its agenda is its kind of
ground. The emit loop, including nesting, emerges from composer re-entry.
A completed journey seals into an Observation carrying the text, the source
value, validity and completeness — provenance and route live in the trace.

The writer refuses to manufacture valid-looking JSON: ambiguous, partial,
unknown, unresolved, unsupported and non-finite values leave no applicable
interaction. Different valid observations of one value may differ in
whitespace, key order or numeric spelling; a canonical request pins key
order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ToWrite:
    """The observation request: which heap value to project outward."""
    value: object
    origin: str = "memory"
    canonical: bool = False


@dataclass(frozen=True)
class Emit:
    """The journey through one value: pending work and emitted pieces.
    Frames: ("value", v) awaiting projection, ("items", rest, emitted) an
    open array, ("pairs", rest, emitted) an open object."""
    stack: tuple
    out: tuple
    origin: str
    canonical: bool


@dataclass(frozen=True)
class Observation:
    """A serialized observation of a source value, inspectable on the heap."""
    text: str
    source: object
    valid: bool
    complete: bool
    origin: str


_ESCAPED = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t",
            "\r": "\\r", "\b": "\\b", "\f": "\\f"}


def _escape(text: str) -> str:
    out = ['"']
    for ch in text:
        if ch in _ESCAPED:
            out.append(_ESCAPED[ch])
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _writable(value, depth: int = 64) -> bool:
    """Only a fully known, finite, JSON-shaped value can be observed. An
    unknown, ambiguous, partial or foreign artifact is not nearly valid —
    it is unsupported, and the journey never starts."""
    if depth <= 0:
        return False
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_writable(v, depth - 1) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _writable(v, depth - 1)
                   for k, v in value.items())
    return False


def _top(emit: Emit, kind: str):
    if not emit.stack:
        return None
    frame = emit.stack[-1]
    return frame if frame[0] == kind else None


def start_emit(request: ToWrite) -> Emit | None:
    """A supported value opens a writing journey; anything else is not this
    capability's ground and never becomes an Observation."""
    if not _writable(request.value):
        return None
    return Emit((("value", request.value),), (), request.origin,
                request.canonical)


def put_string(emit: Emit) -> Emit | None:
    frame = _top(emit, "value")
    if frame is None or not isinstance(frame[1], str):
        return None
    return Emit(emit.stack[:-1], emit.out + (_escape(frame[1]),),
                emit.origin, emit.canonical)


def put_number(emit: Emit) -> Emit | None:
    frame = _top(emit, "value")
    if (frame is None or isinstance(frame[1], bool)
            or not isinstance(frame[1], (int, float))):
        return None
    return Emit(emit.stack[:-1], emit.out + (repr(frame[1]),),
                emit.origin, emit.canonical)


def put_word(emit: Emit) -> Emit | None:
    frame = _top(emit, "value")
    if frame is None or not (frame[1] is None or isinstance(frame[1], bool)):
        return None
    word = "null" if frame[1] is None else ("true" if frame[1] else "false")
    return Emit(emit.stack[:-1], emit.out + (word,), emit.origin,
                emit.canonical)


def open_items(emit: Emit) -> Emit | None:
    frame = _top(emit, "value")
    if frame is None or not isinstance(frame[1], (list, tuple)):
        return None
    return Emit(emit.stack[:-1] + (("items", tuple(frame[1]), False),),
                emit.out + ("[",), emit.origin, emit.canonical)


def grow_items(emit: Emit) -> Emit | None:
    frame = _top(emit, "items")
    if frame is None or not frame[1]:
        return None
    comma = (",",) if frame[2] else ()
    return Emit(emit.stack[:-1] + (("items", frame[1][1:], True),
                                   ("value", frame[1][0])),
                emit.out + comma, emit.origin, emit.canonical)


def close_items(emit: Emit) -> Emit | None:
    frame = _top(emit, "items")
    if frame is None or frame[1]:
        return None
    return Emit(emit.stack[:-1], emit.out + ("]",), emit.origin,
                emit.canonical)


def open_pairs(emit: Emit) -> Emit | None:
    frame = _top(emit, "value")
    if frame is None or not isinstance(frame[1], dict):
        return None
    pairs = tuple(sorted(frame[1].items()) if emit.canonical
                  else frame[1].items())
    return Emit(emit.stack[:-1] + (("pairs", pairs, False),),
                emit.out + ("{",), emit.origin, emit.canonical)


def grow_pairs(emit: Emit) -> Emit | None:
    frame = _top(emit, "pairs")
    if frame is None or not frame[1]:
        return None
    key, value = frame[1][0]
    piece = ("," if frame[2] else "") + _escape(key) + ":"
    return Emit(emit.stack[:-1] + (("pairs", frame[1][1:], True),
                                   ("value", value)),
                emit.out + (piece,), emit.origin, emit.canonical)


def close_pairs(emit: Emit) -> Emit | None:
    frame = _top(emit, "pairs")
    if frame is None or frame[1]:
        return None
    return Emit(emit.stack[:-1], emit.out + ("}",), emit.origin,
                emit.canonical)


def seal(emit: Emit, request: ToWrite) -> Observation | None:
    """An empty agenda over the request that opened it completes the
    observation; the text, source and completeness become inspectable."""
    if emit.stack or not emit.out or emit.origin != request.origin:
        return None
    return Observation("".join(emit.out), request.value, True, True,
                       emit.origin)


def _equivalent(a, b) -> bool:
    """Type-sensitive semantic equality for round trips: booleans are not
    numbers, null is a known value distinct from absence, array order
    matters, object-key order does not, numeric spelling does not."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (len(a) == len(b)
                and all(_equivalent(x, y) for x, y in zip(a, b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return (set(a) == set(b)
                and all(_equivalent(v, b[k]) for k, v in a.items()))
    return False
