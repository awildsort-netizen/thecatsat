"""A visited document affords a state for an independently learned format.

This capability opens no files and supplies no syntax conventions. Include it
with world and formatflow and request Native; the Grammar is a heap object
learned separately from source/native-value demonstrations.
"""
from .formatflow import State
from .world import DocumentView


def state(view: DocumentView, max_chars: int = 2048) -> State:
    if view.document is None:
        raise ValueError("; ".join(view.errors) or "No readable document")
    if not 1 <= max_chars <= 8192 or len(view.document.text) > max_chars:
        raise ValueError("Learned-format character limit exceeded")
    return State(view.document.text)
