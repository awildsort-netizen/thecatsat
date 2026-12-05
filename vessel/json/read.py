"""Reading JSON through the medium: parsing as heap evolution.

No parser object walks the text. A Parse state lives on the heap, and each
small capability consumes it and yields the next state only when the text
ahead is its kind of ground — otherwise None, "not applicable here". The
parse loop, including nesting, emerges from composer re-entry; malformed
input simply leaves no applicable interaction. The first Parse product also
widens the discovered neighborhood to this module: building an object opens
routes that were previously out of reach.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..lang import Material, Tokens, _content, _overlap, _words

_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_LITERALS = {"true": True, "false": False, "null": None}
_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
            "n": "\n", "r": "\r", "t": "\t"}


@dataclass(frozen=True)
class Parse:
    """The journey through one text: position, open containers, outcome."""
    text: str
    at: int
    frames: tuple       # ("array", items) | ("object", pairs, pending_key)
    done: tuple | None  # ("value", v) once a top-level value is complete
    origin: str


@dataclass(frozen=True)
class Json:
    value: object
    origin: str


def _whitespace(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _string_at(text: str, i: int) -> tuple[str, int] | None:
    if i >= len(text) or text[i] != '"':
        return None
    out, i = [], i + 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch == "\\":
            mark = text[i + 1:i + 2]
            if mark in _ESCAPES:
                out.append(_ESCAPES[mark])
                i += 2
                continue
            if mark == "u" and i + 6 <= len(text):
                try:
                    out.append(chr(int(text[i + 2:i + 6], 16)))
                except ValueError:
                    return None
                i += 6
                continue
            return None
        out.append(ch)
        i += 1
    return None


def _value_slot(state: Parse) -> int | None:
    """Where a value may begin here, honoring one separating comma."""
    if state.done is not None:
        return None
    i = _whitespace(state.text, state.at)
    if i >= len(state.text):
        return None
    if not state.frames:
        return i
    top = state.frames[-1]
    if top[0] == "array":
        if top[1]:
            if state.text[i] != ",":
                return None
            i = _whitespace(state.text, i + 1)
        return i if i < len(state.text) and state.text[i] != "]" else None
    return i if top[2] is not None else None    # objects wait for a key


def _settled(state: Parse, value, i: int) -> Parse:
    """A completed value sinks into the enclosing container, or finishes."""
    if not state.frames:
        return Parse(state.text, i, (), ("value", value), state.origin)
    top = state.frames[-1]
    if top[0] == "array":
        frame = ("array", top[1] + (value,))
    else:
        frame = ("object", top[1] + ((top[2], value),), None)
    return Parse(state.text, i, state.frames[:-1] + (frame,), None,
                 state.origin)


def take_string(state: Parse) -> Parse | None:
    slot = _value_slot(state)
    found = _string_at(state.text, slot) if slot is not None else None
    return _settled(state, found[0], found[1]) if found else None


def take_number(state: Parse) -> Parse | None:
    slot = _value_slot(state)
    if slot is None:
        return None
    matched = _NUMBER.match(state.text, slot)
    if not matched or matched.start() == matched.end():
        return None
    piece = matched.group()
    value = float(piece) if any(c in piece for c in ".eE") else int(piece)
    return _settled(state, value, matched.end())


def take_word(state: Parse) -> Parse | None:
    slot = _value_slot(state)
    if slot is None:
        return None
    for word, value in _LITERALS.items():
        after = slot + len(word)
        if (state.text.startswith(word, slot)
                and not state.text[after:after + 1].isalnum()):
            return _settled(state, value, after)
    return None


def open_array(state: Parse) -> Parse | None:
    slot = _value_slot(state)
    if slot is None or state.text[slot] != "[":
        return None
    return Parse(state.text, slot + 1, state.frames + (("array", ()),),
                 None, state.origin)


def close_array(state: Parse) -> Parse | None:
    if state.done is not None or not state.frames:
        return None
    top = state.frames[-1]
    if top[0] != "array":
        return None
    i = _whitespace(state.text, state.at)
    if i >= len(state.text) or state.text[i] != "]":
        return None
    opened = Parse(state.text, i, state.frames[:-1], None, state.origin)
    return _settled(opened, list(top[1]), i + 1)


def open_object(state: Parse) -> Parse | None:
    slot = _value_slot(state)
    if slot is None or state.text[slot] != "{":
        return None
    return Parse(state.text, slot + 1,
                 state.frames + (("object", (), None),), None, state.origin)


def take_key(state: Parse) -> Parse | None:
    if state.done is not None or not state.frames:
        return None
    top = state.frames[-1]
    if top[0] != "object" or top[2] is not None:
        return None
    i = _whitespace(state.text, state.at)
    if top[1]:
        if i >= len(state.text) or state.text[i] != ",":
            return None
        i = _whitespace(state.text, i + 1)
    found = _string_at(state.text, i)
    if not found:
        return None
    key, j = found
    j = _whitespace(state.text, j)
    if j >= len(state.text) or state.text[j] != ":":
        return None
    frame = ("object", top[1], key)
    return Parse(state.text, j + 1, state.frames[:-1] + (frame,), None,
                 state.origin)


def close_object(state: Parse) -> Parse | None:
    if state.done is not None or not state.frames:
        return None
    top = state.frames[-1]
    if top[0] != "object" or top[2] is not None:
        return None
    i = _whitespace(state.text, state.at)
    if i >= len(state.text) or state.text[i] != "}":
        return None
    opened = Parse(state.text, i, state.frames[:-1], None, state.origin)
    return _settled(opened, dict(top[1]), i + 1)


def finish_json(state: Parse) -> Json | None:
    if state.done is None or state.frames:
        return None
    if _whitespace(state.text, state.at) != len(state.text):
        return None
    return Json(state.done[1], state.origin)


def _leaves(value, path):
    if isinstance(value, dict):
        for key, member in value.items():
            yield from _leaves(member, path + (str(key),))
    elif isinstance(value, list):
        for index, member in enumerate(value):
            yield from _leaves(member, path + (str(index),))
    else:
        label = " ".join(path) or "the value"
        if value is True:
            shown = "true"
        elif value is False:
            shown = "false"
        elif value is None:
            shown = "null"
        else:
            shown = value
        yield f"{label} is {shown}."


def peek(json: Json, tokens: Tokens) -> Material | None:
    """Parsed leaves that face the prompt become quotable material."""
    asked = _content(tokens.words)
    scored = sorted(
        ((_overlap(asked, _content(_words(line))), i, line)
         for i, line in enumerate(_leaves(json.value, ()))),
        key=lambda item: (-item[0], item[1]))
    kept = tuple(line for match, _, line in scored[:4] if match > 0)
    return Material(kept, json.origin) if kept else None
