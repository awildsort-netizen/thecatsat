"""Authored JSON grammar atoms, applied by the composer over immutable states.

This is not grammar induction. Function applicability, order and re-entry are
composed; examples can favor alternative numeric interpretations. No capability
calls another capability, recursively dispatches a value, or loops over input.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re


_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_HEX = re.compile(r"[0-9a-fA-F]{4}")
_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_DEPTH = 64


@dataclass(frozen=True)
class Frame:
    kind: str
    items: tuple = ()
    key: str | None = None


@dataclass(frozen=True)
class State:
    source: str
    cursor: int = 0
    frames: tuple[Frame, ...] = ()
    expect: str = "value"
    value: object = None


@dataclass(frozen=True)
class StringState:
    source: str
    cursor: int
    frames: tuple[Frame, ...]
    role: str
    text: str = ""
    high: int = 0


@dataclass(frozen=True)
class Valued:
    source: str
    end: int
    frames: tuple[Frame, ...]
    value: object


@dataclass(frozen=True)
class ParsedJSON:
    value: object


def _require(condition, message="Grammar atom is not applicable"):
    if not condition:
        raise ValueError(message)


def _char(state):
    return state.source[state.cursor:state.cursor+1]


def _ready(state):
    return state.expect in ("value", "array_first", "array_next")


def _number(state):
    _require(_ready(state))
    match = _NUMBER.match(state.source, state.cursor)
    _require(match is not None)
    return match


def _flush(state):
    return state.text + (chr(state.high) if state.high else "")


def whitespace(state: State) -> State:
    _require(bool(_char(state)) and _char(state) in " \n\r\t")
    return replace(state, cursor=state.cursor+1)


def array_open(state: State) -> State:
    _require(_ready(state) and _char(state) == "[")
    _require(len(state.frames) < _DEPTH, "JSON depth limit reached")
    return State(state.source, state.cursor+1, state.frames + (Frame("array"),), "array_first")


def object_open(state: State) -> State:
    _require(_ready(state) and _char(state) == "{")
    _require(len(state.frames) < _DEPTH, "JSON depth limit reached")
    return State(state.source, state.cursor+1, state.frames + (Frame("object"),), "object_first")


def array_close(state: State) -> Valued:
    _require(state.expect in ("array_first", "array_after") and _char(state) == "]")
    _require(bool(state.frames) and state.frames[-1].kind == "array")
    return Valued(state.source, state.cursor+1, state.frames[:-1], list(state.frames[-1].items))


def object_close(state: State) -> Valued:
    _require(state.expect in ("object_first", "object_after") and _char(state) == "}")
    _require(bool(state.frames) and state.frames[-1].kind == "object")
    return Valued(state.source, state.cursor+1, state.frames[:-1], dict(state.frames[-1].items))


def array_separator(state: State) -> State:
    _require(state.expect == "array_after" and _char(state) == ",")
    return replace(state, cursor=state.cursor+1, expect="array_next")


def object_separator(state: State) -> State:
    _require(state.expect == "object_after" and _char(state) == ",")
    return replace(state, cursor=state.cursor+1, expect="object_next")


def colon(state: State) -> State:
    _require(state.expect == "colon" and _char(state) == ":")
    return replace(state, cursor=state.cursor+1, expect="value")


def integer(state: State) -> Valued:
    match = _number(state)
    _require(not any(character in match.group() for character in ".eE"))
    return Valued(state.source, match.end(), state.frames, int(match.group()))


def floating(state: State) -> Valued:
    match = _number(state)
    value = float(match.group())
    _require(math.isfinite(value), "Only finite JSON numbers are supported")
    return Valued(state.source, match.end(), state.frames, value)


def true(state: State) -> Valued:
    _require(_ready(state) and state.source.startswith("true", state.cursor))
    return Valued(state.source, state.cursor+4, state.frames, True)


def false(state: State) -> Valued:
    _require(_ready(state) and state.source.startswith("false", state.cursor))
    return Valued(state.source, state.cursor+5, state.frames, False)


def null(state: State) -> Valued:
    _require(_ready(state) and state.source.startswith("null", state.cursor))
    return Valued(state.source, state.cursor+4, state.frames, None)


def string_open(state: State) -> StringState:
    _require(_char(state) == '"')
    key = state.expect in ("object_first", "object_next")
    _require(key or _ready(state))
    return StringState(state.source, state.cursor+1, state.frames, "key" if key else "value")


def string_character(state: StringState) -> StringState:
    character = _char(state)
    _require(bool(character) and character not in ('"', "\\") and ord(character) >= 32)
    return replace(state, cursor=state.cursor+1, text=_flush(state)+character, high=0)


def string_escape(state: StringState) -> StringState:
    _require(_char(state) == "\\")
    escaped = state.source[state.cursor+1:state.cursor+2]
    _require(escaped in _ESCAPES)
    return replace(state, cursor=state.cursor+2, text=_flush(state)+_ESCAPES[escaped], high=0)


def string_unicode(state: StringState) -> StringState:
    _require(state.source[state.cursor:state.cursor+2] == "\\u")
    digits = state.source[state.cursor+2:state.cursor+6]
    _require(_HEX.fullmatch(digits) is not None)
    code = int(digits, 16)
    if state.high and 0xDC00 <= code <= 0xDFFF:
        text = state.text + chr(0x10000 + ((state.high-0xD800) << 10) + code-0xDC00)
        return replace(state, cursor=state.cursor+6, text=text, high=0)
    text = _flush(state)
    high = code if 0xD800 <= code <= 0xDBFF else 0
    return replace(state, cursor=state.cursor+6, text=text if high else text+chr(code), high=high)


def string_end(state: StringState) -> Valued:
    _require(state.role == "value" and _char(state) == '"')
    return Valued(state.source, state.cursor+1, state.frames, _flush(state))


def string_key(state: StringState) -> State:
    _require(state.role == "key" and _char(state) == '"')
    _require(bool(state.frames) and state.frames[-1].kind == "object")
    frame = replace(state.frames[-1], key=_flush(state))
    return State(state.source, state.cursor+1, state.frames[:-1] + (frame,), "colon")


def array_item(value: Valued) -> State:
    _require(bool(value.frames) and value.frames[-1].kind == "array")
    frame = replace(value.frames[-1], items=value.frames[-1].items + (value.value,))
    return State(value.source, value.end, value.frames[:-1] + (frame,), "array_after")


def object_member(value: Valued) -> State:
    _require(bool(value.frames) and value.frames[-1].kind == "object" and value.frames[-1].key is not None)
    frame = value.frames[-1]
    frame = replace(frame, items=frame.items + ((frame.key, value.value),), key=None)
    return State(value.source, value.end, value.frames[:-1] + (frame,), "object_after")


def root_value(value: Valued) -> State:
    _require(not value.frames)
    return State(value.source, value.end, (), "done", value.value)


def finish(state: State) -> ParsedJSON:
    _require(state.expect == "done" and not state.frames and state.cursor == len(state.source), "No complete JSON value at this state")
    return ParsedJSON(state.value)
