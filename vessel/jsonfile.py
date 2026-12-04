"""A file observation can supply a grammar state without format dispatch.

Include this module, ``world`` and ``jsonlang`` in a composer and request
``ParsedJSON``. File permissions/recognition belong to the world; JSON syntax
belongs to the grammar. This bridge neither opens files nor parses values.
"""
from .jsonlang import State
from .world import DocumentView


def state(view: DocumentView, max_chars: int = 4096) -> State:
    if view.document is None:
        raise ValueError("; ".join(view.errors) or "No readable document")
    if not 1 <= max_chars <= 16384 or len(view.document.text) > max_chars:
        raise ValueError("JSON input character limit exceeded")
    return State(view.document.text)
