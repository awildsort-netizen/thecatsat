"""Request JSON reading through authored grammar atoms and learned numeric choice.

Prototype limits: 4096 input characters by default, depth 64, finite numbers,
bounded calls. The supplied grammar is not inferred from arbitrary examples.
The production modules do not import the JSON library or recursively dispatch.
"""
from __future__ import annotations

from .compose import Composer, Example, Missing
from . import jsonlang


def _reader(*extensions):
    engine = Composer(jsonlang, *extensions, width=3, max_depth=12, max_calls=128, horizon=16)
    # These executable observations select among two compatible numeric
    # interpretations. They supply no grammar edges or parsing workflow.
    lessons = ("0", "-2", "13")
    engine.learn([Example(jsonlang.ParsedJSON, {"state": jsonlang.State(source)},
                          jsonlang.ParsedJSON(int(source))) for source in lessons])
    engine.width = 1
    return engine


def read(source: str, *, max_chars: int = 4096, max_calls: int | None = None) -> object:
    if not isinstance(source, str):
        raise TypeError("JSON reading requires a source string")
    if not 1 <= max_chars <= 16384 or len(source) > max_chars:
        raise ValueError("JSON input character limit exceeded")
    if max_calls is not None and not 1 <= max_calls <= 200000:
        raise ValueError("JSON call budget must be between 1 and 200000")
    engine = _reader()
    engine.max_depth = 4 * len(source) + 16
    engine.max_calls = max_calls if max_calls is not None else min(200000, 64*len(source)+64)
    try:
        return engine.solve(jsonlang.ParsedJSON, {"state": jsonlang.State(source)}, stop=lambda _: True).value
    except Missing as exc:
        raise ValueError("Cannot read JSON within the supplied grammar and bounds: " + str(exc)) from exc
