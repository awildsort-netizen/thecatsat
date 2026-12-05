"""Chunked JSON: local sections, explicit seams, honest boundaries.

A chunk is a source interval that may begin and end anywhere — inside a
string, an escape, a number, a literal. Each chunk is surveyed under the
lexical-state hypotheses its position allows ("outside any string", "inside
a string", "inside a string, mid-escape"), producing local readings whose
edges stay honestly partial: a raw lead that may continue an earlier token,
interior tokens that are certain, a raw tail that may continue in the next
chunk. Seams between adjacent fragments are explicit heap artifacts, and
ordinary joiner functions glue compatible readings, splicing strings,
escapes, numbers and literals split across the boundary. An unmatched closer
is outward boundary information, never a reason to invent a parent; values
already built stay built. Unknown stays distinct from JSON null because the
unknown is simply never represented as a value.

Completeness is the consumer's demand, not a prerequisite: `pluck` reads a
locally complete field from a lone fragment, while `finish_fragment` builds
the one strict value only when a fragment covers the whole document with no
unresolved edges — and malformed input still fails there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .read import Json, _string_at, _NUMBER

_CONT = re.compile(r"[0-9A-Za-z+\-.]+")   # chars that can extend a token
_LITERALS = {"true": True, "false": False, "null": None}
_WS = " \t\r\n"
_HYPOTHESES = ("outside", "string", "escape")


@dataclass(frozen=True)
class Chunk:
    """A source interval of one document, cut anywhere."""
    text: str
    start: int
    total: int
    origin: str

    @classmethod
    def split(cls, text: str, cuts, origin: str = "chunks") -> tuple:
        marks = [0, *sorted({c for c in cuts if 0 < c < len(text)}),
                 len(text)]
        return tuple(cls(text[a:b], a, len(text), origin)
                     for a, b in zip(marks, marks[1:]))


@dataclass(frozen=True)
class Reading:
    """One chunk read under one lexical-state hypothesis.

    `lead` is raw source that may continue a token begun in an earlier chunk;
    `tail` is an unresolved right edge: ("scalar", raw, start) for a run that
    may continue, or ("string", raw, escaped, start) for an open string.
    `lead_open` means the lead ran to the right edge without resolving, so
    the whole chunk is still potentially the middle of one token.
    """
    hypothesis: str
    lead: str
    lead_open: bool
    lead_escaped: bool
    tokens: tuple
    tail: tuple | None


@dataclass(frozen=True)
class Fragment:
    """A local section: everything honestly known about one source span."""
    start: int
    end: int
    total: int
    origin: str
    readings: tuple


@dataclass(frozen=True)
class Seam:
    """The explicit boundary artifact between two adjacent fragments."""
    left: Fragment
    right: Fragment
    at: int
    origin: str
    states: tuple    # left-edge hypotheses that can meet across this seam


@dataclass(frozen=True)
class FieldAsk:
    """A local observation request: one field, wherever it is complete."""
    name: str


@dataclass(frozen=True)
class Found:
    """A locally complete field, with provenance and honest uncertainty:
    `assumed` is True while other lexical hypotheses remain viable."""
    name: str
    value: object
    start: int
    end: int
    origin: str
    assumed: bool


# ------------------------------------------------------------------ lexing

def _scan_string(text: str, i: int, escaped: bool = False):
    """From inside a string, find the closing quote.
    Returns (close_index, False) or (None, escaped_at_end)."""
    esc = escaped
    while i < len(text):
        ch = text[i]
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            return i, False
        i += 1
    return None, esc


def _decode(raw: str) -> str | None:
    """Decode one complete raw string token, escapes and all."""
    found = _string_at(raw, 0)
    return found[0] if found and found[1] == len(raw) else None


def _fresh(raw: str, start: int) -> tuple | None:
    """A run of token characters at a confirmed boundary becomes one token."""
    if _NUMBER.fullmatch(raw):
        return ("number", raw, start, start + len(raw))
    if raw in _LITERALS:
        return ("word", raw, start, start + len(raw))
    return None


def _lex(chunk: Chunk, hypothesis: str) -> Reading | None:
    """Read one chunk under one start-state hypothesis; None if the text
    cannot be that kind of ground."""
    text, base = chunk.text, chunk.start
    if not text:
        return Reading(hypothesis, "", True, hypothesis == "escape", (), None)
    i = 0
    lead = ""
    if hypothesis != "outside":
        close, esc = _scan_string(text, 0, hypothesis == "escape")
        if close is None:
            return Reading(hypothesis, text, True, esc, (), None)
        lead = text[:close + 1]
        i = close + 1
    elif base > 0:
        matched = _CONT.match(text)
        if matched:
            lead = matched.group()
            i = matched.end()
            if i == len(text):
                return Reading(hypothesis, lead, True, False, (), None)
    tokens: list = []
    tail = None
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _WS:
            i += 1
            continue
        if ch in "{}[],:":
            tokens.append(("punct", ch, base + i, base + i + 1))
            i += 1
            continue
        if ch == '"':
            close, esc = _scan_string(text, i + 1)
            if close is None:
                tail = ("string", text[i:], esc, base + i)
                break
            raw = text[i:close + 1]
            decoded = _decode(raw)
            if decoded is None:
                return None            # a bad escape: this hypothesis dies
            tokens.append(("string", decoded, base + i, base + close + 1))
            i = close + 1
            continue
        run = _CONT.match(text, i)
        if not run:
            return None                # no JSON token can start here
        raw = run.group()
        if run.end() == n:
            tail = ("scalar", raw, base + i)    # may continue next chunk
            break
        token = _fresh(raw, base + i)
        if token is None:
            return None
        tokens.append(token)
        i = run.end()
    return Reading(hypothesis, lead, False, False, tuple(tokens), tail)


def survey_chunk(chunk: Chunk) -> Fragment | None:
    """Open one chunk under every hypothesis its position allows. A chunk
    that starts the document can only begin outside a string; any other
    chunk may have begun inside a string owned by an earlier chunk."""
    allowed = ("outside",) if chunk.start == 0 else _HYPOTHESES
    readings = tuple(r for r in (_lex(chunk, h) for h in allowed)
                     if r is not None)
    if not readings:
        return None
    return Fragment(chunk.start, chunk.start + len(chunk.text), chunk.total,
                    chunk.origin, readings)


# ------------------------------------------------------------------ gluing

def _end_state(reading: Reading) -> tuple:
    """The lexical state at a reading's right edge."""
    if reading.tail is not None:
        if reading.tail[0] == "string":
            return ("string", reading.tail[2])
        return ("pending", reading.tail[1])
    if reading.lead_open:
        if reading.hypothesis == "outside":
            return ("continuing",)     # still inside the token the lead extends
        return ("string", reading.lead_escaped)
    return ("pending", "")


def _needs(state: tuple) -> str:
    """Which right-hand start hypothesis a left-edge state can meet."""
    if state[0] == "string":
        return "escape" if state[1] else "string"
    return "outside"


def _join(left: Reading, right: Reading, at: int) -> Reading | None:
    """Splice two adjacent readings into one; None if they cannot agree.
    `at` is the absolute source position of the seam."""
    state = _end_state(left)
    if left.lead_open:
        # The left is entirely an unresolved lead; the right extends it.
        return Reading(left.hypothesis, left.lead + right.lead,
                       right.lead_open, right.lead_escaped,
                       right.tokens, right.tail)
    if state[0] == "string":
        raw, start = left.tail[1], left.tail[3]
        combined = raw + right.lead
        if right.lead_open:
            return Reading(left.hypothesis, left.lead, False, False,
                           left.tokens,
                           ("string", combined, right.lead_escaped, start))
        decoded = _decode(combined)
        if decoded is None:
            return None
        token = ("string", decoded, start, start + len(combined))
        return Reading(left.hypothesis, left.lead, False, False,
                       left.tokens + (token,) + right.tokens, right.tail)
    pending = state[1]
    start = left.tail[2] if left.tail is not None else at
    combined = pending + right.lead
    if right.lead_open:
        tail = ("scalar", combined, start) if combined else None
        return Reading(left.hypothesis, left.lead, False, False,
                       left.tokens, tail)
    middle: tuple = ()
    if combined:
        token = _fresh(combined, start)
        if token is None:
            return None
        middle = (token,)
    return Reading(left.hypothesis, left.lead, False, False,
                   left.tokens + middle + right.tokens, right.tail)


def abut(left: Fragment, right: Fragment) -> Seam | None:
    """Two fragments of the same document meeting edge to edge produce an
    explicit seam carrying which hypotheses could meet across it."""
    if (left.origin != right.origin or left.total != right.total
            or left.end != right.start or left == right):
        return None
    offered = {r.hypothesis: r for r in right.readings}
    states = tuple(sorted({l.hypothesis for l in left.readings
                           if _needs(_end_state(l)) in offered}))
    return Seam(left, right, left.end, left.origin, states)


def glue_seam(seam: Seam) -> Fragment | None:
    """Join compatible sections across a seam. Each surviving left reading
    picks the right reading its end state requires; hypotheses that cannot
    meet simply die, and if none survive the seam cannot be glued."""
    offered = {r.hypothesis: r for r in seam.right.readings}
    glued = []
    for left in seam.left.readings:
        right = offered.get(_needs(_end_state(left)))
        if right is None:
            continue
        joined = _join(left, right, seam.at)
        if joined is not None:
            glued.append(joined)
    if not glued:
        return None
    return Fragment(seam.left.start, seam.right.end, seam.left.total,
                    seam.origin, tuple(glued))


# --------------------------------------------------------------- structure

def _value_at(tokens: tuple, i: int):
    """A complete value starting at token i: (value, next_index) or None."""
    if i >= len(tokens):
        return None
    kind, val, _, _ = tokens[i]
    if kind == "string":
        return val, i + 1
    if kind == "number":
        return (float(val) if any(c in val for c in ".eE") else int(val),
                i + 1)
    if kind == "word":
        return _LITERALS[val], i + 1
    if kind == "punct" and val == "[":
        i += 1
        items: list = []
        if i < len(tokens) and tokens[i][:2] == ("punct", "]"):
            return items, i + 1
        while True:
            got = _value_at(tokens, i)
            if got is None:
                return None
            member, i = got
            items.append(member)
            if i >= len(tokens) or tokens[i][0] != "punct":
                return None
            if tokens[i][1] == ",":
                i += 1
                continue
            if tokens[i][1] == "]":
                return items, i + 1
            return None
    if kind == "punct" and val == "{":
        i += 1
        pairs: dict = {}
        if i < len(tokens) and tokens[i][:2] == ("punct", "}"):
            return pairs, i + 1
        while True:
            if i >= len(tokens) or tokens[i][0] != "string":
                return None
            key = tokens[i][1]
            i += 1
            if i >= len(tokens) or tokens[i][:2] != ("punct", ":"):
                return None
            got = _value_at(tokens, i + 1)
            if got is None:
                return None
            pairs[key], i = got
            if i >= len(tokens) or tokens[i][0] != "punct":
                return None
            if tokens[i][1] == ",":
                i += 1
                continue
            if tokens[i][1] == "}":
                return pairs, i + 1
            return None
    return None


def _build(tokens: tuple):
    """Strictly one complete value covering every token, or None."""
    got = _value_at(tokens, 0)
    if got is None or got[1] != len(tokens):
        return None
    return ("value", got[0])


def _pairs(tokens: tuple) -> tuple:
    """Every locally complete "key": value, wherever it sits — inside
    containers the fragment owns or in structure owned by chunks elsewhere."""
    out = []
    for i in range(len(tokens) - 2):
        if (tokens[i][0] == "string"
                and tokens[i + 1][:2] == ("punct", ":")):
            got = _value_at(tokens, i + 2)
            if got is not None:
                value, j = got
                out.append((tokens[i][1], value, tokens[i][2],
                            tokens[j - 1][3]))
    return tuple(out)


def _boundary(tokens: tuple) -> tuple:
    """(values, closers_out, opens): complete values at the fragment's
    floating level, unexplained closers preserved as outward boundary
    information, and openers whose close lies in a later chunk. Nothing is
    wrapped in an invented parent to look complete."""
    values = []
    i = 0
    while i < len(tokens):
        got = _value_at(tokens, i)
        if got is None:
            i += 1
            continue
        value, j = got
        values.append((value, tokens[i][2], tokens[j - 1][3]))
        i = j
    opens: list = []
    closers = []
    for kind, val, a, _ in tokens:
        if kind != "punct":
            continue
        if val in "{[":
            opens.append((val, a))
        elif val in "}]":
            if opens:
                opens.pop()
            else:
                closers.append((val, a))
    return tuple(values), tuple(closers), tuple(opens)


# ------------------------------------------------------------- observation

def finish_fragment(fragment: Fragment) -> Json | None:
    """A complete document is a fragment with no unresolved holes: full
    coverage, the outside reading, resolved edges, one strict value.
    Globally malformed input still has no complete reading."""
    if fragment.start != 0 or fragment.end != fragment.total:
        return None
    for reading in fragment.readings:
        if reading.hypothesis != "outside" or reading.lead:
            continue
        tokens = reading.tokens
        if reading.tail is not None:
            if reading.tail[0] == "string":
                return None            # unterminated string at document end
            token = _fresh(reading.tail[1], reading.tail[2])
            if token is None:
                return None
            tokens = tokens + (token,)
        built = _build(tokens)
        if built is None:
            return None
        return Json(built[1], fragment.origin)
    return None


def pluck(fragment: Fragment, ask: FieldAsk) -> Found | None:
    """Consume a fragment directly: one locally complete field, without any
    demand that the rest of the document be glued. The reading that begins
    outside a string answers; if other hypotheses remain viable the answer
    honestly carries that assumption rather than hiding it."""
    reading = next((r for r in fragment.readings
                    if r.hypothesis == "outside"), None)
    if reading is None:
        return None
    matches = [(key, value, a, b) for key, value, a, b
               in _pairs(reading.tokens) if key == ask.name]
    if not matches:
        return None
    first = matches[0]
    if any(m[1] != first[1] for m in matches[1:]):
        return None                    # several values: locally ambiguous
    return Found(first[0], first[1], first[2], first[3], fragment.origin,
                 len(fragment.readings) > 1)
