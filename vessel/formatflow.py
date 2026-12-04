"""Generic delimited-native-value interactions parameterized by learned rules.

No JSON symbols, literal spellings or existing JSON parser enter this module.
The recursive collection combinator family is authored; textual conventions
come from Grammar. Composer scheduling and changed heap objects do the reading.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from .formatlearn import Grammar, _safe


_DECIMAL = re.compile(r"-?[0-9]+")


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
    role: str = "value"
    value: object = None


@dataclass(frozen=True)
class StringState:
    source: str
    cursor: int
    frames: tuple[Frame, ...]
    role: str
    text: str = ""


@dataclass(frozen=True)
class Valued:
    source: str
    end: int
    frames: tuple[Frame, ...]
    value: object


@dataclass(frozen=True)
class Native:
    value: object
    source: str = ""


def _require(condition):
    if not condition:
        raise ValueError("Learned production is not applicable")


def _ready(state):
    return state.role in ("value", "sequence_first", "sequence_next")


def sequence_open(state: State, grammar: Grammar) -> State:
    _require(_ready(state) and state.source.startswith(grammar.sequence.prefix, state.cursor))
    _require(len(state.frames) < 32)
    return State(state.source, state.cursor+len(grammar.sequence.prefix), state.frames+(Frame("sequence"),), "sequence_first")


def mapping_open(state: State, grammar: Grammar) -> State:
    _require(_ready(state) and state.source.startswith(grammar.mapping.prefix, state.cursor))
    _require(len(state.frames) < 32)
    return State(state.source, state.cursor+len(grammar.mapping.prefix), state.frames+(Frame("mapping"),), "mapping_first")


def sequence_close(state: State, grammar: Grammar) -> Valued:
    _require(state.role in ("sequence_first", "sequence_after") and state.source.startswith(grammar.sequence.suffix, state.cursor))
    _require(bool(state.frames) and state.frames[-1].kind == "sequence")
    return Valued(state.source, state.cursor+len(grammar.sequence.suffix), state.frames[:-1], list(state.frames[-1].items))


def mapping_close(state: State, grammar: Grammar) -> Valued:
    _require(state.role in ("mapping_first", "mapping_after") and state.source.startswith(grammar.mapping.suffix, state.cursor))
    _require(bool(state.frames) and state.frames[-1].kind == "mapping")
    return Valued(state.source, state.cursor+len(grammar.mapping.suffix), state.frames[:-1], dict(state.frames[-1].items))


def sequence_separator(state: State, grammar: Grammar) -> State:
    _require(state.role == "sequence_after" and state.source.startswith(grammar.sequence.separator, state.cursor))
    return replace(state, cursor=state.cursor+len(grammar.sequence.separator), role="sequence_next")


def mapping_separator(state: State, grammar: Grammar) -> State:
    _require(state.role == "mapping_after" and state.source.startswith(grammar.mapping.separator, state.cursor))
    return replace(state, cursor=state.cursor+len(grammar.mapping.separator), role="mapping_next")


def key_separator(state: State, grammar: Grammar) -> State:
    _require(state.role == "key_separator" and state.source.startswith(grammar.mapping.key_separator, state.cursor))
    return replace(state, cursor=state.cursor+len(grammar.mapping.key_separator), role="value")


def integer(state: State, grammar: Grammar) -> Valued:
    _require(_ready(state) and state.source.startswith(grammar.integer.prefix, state.cursor))
    match = _DECIMAL.match(state.source, state.cursor+len(grammar.integer.prefix))
    _require(match is not None)
    value = int(match.group())
    _require(str(value) == match.group() and len(match.group()) <= 32)
    _require(state.source.startswith(grammar.integer.suffix, match.end()))
    return Valued(state.source, match.end()+len(grammar.integer.suffix), state.frames, value)


def literal(state: State, grammar: Grammar) -> Valued:
    _require(_ready(state))
    matches = [item for item in grammar.literals if state.source.startswith(item.source, state.cursor)]
    _require(len(matches) == 1)
    item = matches[0]
    return Valued(state.source, state.cursor+len(item.source), state.frames, item.value)


def string_open(state: State, grammar: Grammar) -> StringState:
    _require(state.source.startswith(grammar.string.prefix, state.cursor))
    key = state.role in ("mapping_first", "mapping_next")
    _require(key or _ready(state))
    return StringState(state.source, state.cursor+len(grammar.string.prefix), state.frames, "key" if key else "value")


def string_character(state: StringState, grammar: Grammar) -> StringState:
    _require(not state.source.startswith(grammar.string.suffix, state.cursor))
    character = state.source[state.cursor:state.cursor+1]
    _require(bool(character) and _safe(character) and len(state.text) < 64)
    return replace(state, cursor=state.cursor+1, text=state.text+character)


def string_end(state: StringState, grammar: Grammar) -> Valued:
    _require(state.role == "value" and state.source.startswith(grammar.string.suffix, state.cursor))
    return Valued(state.source, state.cursor+len(grammar.string.suffix), state.frames, state.text)


def string_key(state: StringState, grammar: Grammar) -> State:
    _require(state.role == "key" and state.source.startswith(grammar.string.suffix, state.cursor))
    _require(bool(state.frames) and state.frames[-1].kind == "mapping")
    frame = replace(state.frames[-1], key=state.text)
    return State(state.source, state.cursor+len(grammar.string.suffix), state.frames[:-1]+(frame,), "key_separator")


def sequence_item(value: Valued) -> State:
    _require(bool(value.frames) and value.frames[-1].kind == "sequence")
    frame = replace(value.frames[-1], items=value.frames[-1].items+(value.value,))
    return State(value.source, value.end, value.frames[:-1]+(frame,), "sequence_after")


def mapping_item(value: Valued) -> State:
    _require(bool(value.frames) and value.frames[-1].kind == "mapping" and value.frames[-1].key is not None)
    frame = value.frames[-1]
    frame = replace(frame, items=frame.items+((frame.key, value.value),), key=None)
    return State(value.source, value.end, value.frames[:-1]+(frame,), "mapping_after")


def root_value(value: Valued) -> State:
    _require(not value.frames)
    return State(value.source, value.end, (), "done", value.value)


def finish(state: State) -> Native:
    _require(state.role == "done" and not state.frames and state.cursor == len(state.source))
    return Native(state.value, state.source)
