"""Training shapes the medium, not routes.

Conversations teach three things: language transitions, prompt→response
affinities, and — by actually running the composer on each taught exchange —
credit for the capabilities that carried successful journeys. The route is a
trace; the credit is the learned navigation.
"""
from __future__ import annotations

import json
from pathlib import Path

from .compose import Budget, Missing, compose, discover
from .heap import Heap
from . import lang
from .lang import Prompt, Reply, _content, _overlap, _words, split_sentences
from .model import Model

max_corpus_bytes = 262144
good_enough = 0.3


def observe_exchange(model: Model, user: str, assistant: str) -> None:
    model.lessons.append([user, assistant])
    _observe_sentences(model, assistant)
    asked = _content(_words(user))
    answered = _content(_words(assistant))
    for term in asked:
        bucket = model.affinity.setdefault(term, {})
        for word in answered:
            bucket[word] = bucket.get(word, 0) + 1
    model.trained_rows += 1


def observe_text(model: Model, text: str) -> None:
    """Plain documents enrich the language material without teaching replies."""
    _observe_sentences(model, text)


def _observe_sentences(model: Model, text: str) -> None:
    for sentence in split_sentences(text):
        words = list(_words(sentence))
        if words and words[-1] not in ".!?":
            words.append(".")
        if len(words) < 3:
            continue
        start = " ".join(words[:2])
        model.starts[start] = model.starts.get(start, 0) + 1
        for i in range(len(words) - 2):
            key = " ".join(words[i:i + 2])
            bucket = model.transitions.setdefault(key, {})
            bucket[words[i + 2]] = bucket.get(words[i + 2], 0) + 1


def rows(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def train(samples: str | Path, *, seed: int = 7) -> Model:
    model = Model(seed=seed)
    root = Path(samples)
    for path in sorted(root.rglob("*.jsonl")):
        for row in rows(path):
            if isinstance(row, dict) and "user" in row and "assistant" in row:
                observe_exchange(model, str(row["user"]), str(row["assistant"]))
    for path in sorted(root.rglob("*.txt")):
        try:
            if path.stat().st_size <= max_corpus_bytes:
                observe_text(model, path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    calibrate(model)
    return model


def calibrate(model: Model) -> None:
    """Re-live each taught exchange through the composer. Journeys that reach
    a sufficiently similar reply earn credit for every capability in the
    winner's ancestry. No path is stored — only affinity."""
    caps, consts = discover(lang)
    for user, assistant in model.lessons:
        heap = Heap("calibration")
        heap.add(Prompt(user), "prompt")
        heap.add(model, "model")
        try:
            outcome = compose(Reply, heap, caps, consts, credit=model.credit,
                              budget=Budget(calls=160))
        except Missing:
            continue
        match = _overlap(_content(_words(outcome.value.text)),
                         _content(_words(assistant)))
        if match < good_enough:
            continue
        for ancestor in heap.ancestry(outcome.entity):
            producer = ancestor.producer
            if producer and producer not in ("constant", "update"):
                model.credit[producer] = round(
                    min(2.0, model.credit.get(producer, 0.0) + 0.1 * match), 4)
