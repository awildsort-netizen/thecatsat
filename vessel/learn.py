"""Training shapes the medium, not routes.

Conversations teach three things: language transitions, prompt→response
affinities, and — by running the composer on each taught exchange and
rehearsing document lookups through the world — credit for the capabilities,
bindings and roles that carried successful journeys. The route is a trace;
the credit is the learned navigation.
"""
from __future__ import annotations

import json
from pathlib import Path

from .compose import Budget, Missing, compose
from .heap import Heap
from .jsonread import _leaves
from .lang import Prompt, Reply, _content, _overlap, _words, split_sentences
from .model import Model
from .world import World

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
    rehearse(model, root)
    return model


def _reward(model: Model, trace, match: float) -> None:
    """Credit everything the winner's recorded journey actually relied on:
    the capabilities, the parameter↔role bindings, the provenance of each
    bound value, and the roles that proved useful. No path is stored."""
    ancestry = {a["ident"] for a in trace.winner["ancestry"]}

    def bump(key: str, amount: float) -> None:
        model.credit[key] = round(
            min(2.0, model.credit.get(key, 0.0) + amount), 4)

    for event in trace.events:
        if event["kind"] != "product" or event["ident"] not in ancestry:
            continue
        producer = event["producer"]
        bump(producer, 0.1 * match)
        bump("role=" + event["role"], 0.02 * match)
        for parameter, role, source in event.get("via", ()):
            bump(f"{producer}:{parameter}={role}", 0.05 * match)
            if source and source not in ("constant", "update"):
                bump(f"{producer}:{parameter}<{source}", 0.05 * match)


def calibrate(model: Model) -> None:
    """Re-live each taught exchange through the composer. Journeys that reach
    a sufficiently similar reply earn navigation credit."""
    for user, assistant in model.lessons:
        heap = Heap("calibration")
        heap.add(Prompt(user), "prompt")
        heap.add(model, "model")
        try:
            outcome = compose(Reply, heap, credit=model.credit,
                              budget=Budget(calls=160))
        except Missing:
            continue
        match = _overlap(_content(_words(outcome.value.text)),
                         _content(_words(assistant)))
        if match >= good_enough:
            _reward(model, outcome.trace, match)


def rehearse(model: Model, root: Path) -> None:
    """Field exercises: rediscover each document sentence from its own words,
    navigating the world. Promising ground earns credit; no path is stored."""
    pages = sorted(root.rglob("*.txt"))
    if not pages:
        return
    world = World.at(root)
    for page in pages:
        try:
            if page.stat().st_size > max_corpus_bytes:
                continue
            text = page.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for sentence in split_sentences(text)[:2]:
            probes = sorted(_content(_words(sentence)),
                            key=lambda w: (-len(w), w))[:3]
            if len(probes) < 2:
                continue
            heap = Heap("rehearsal")
            heap.add(Prompt(" ".join(probes)), "prompt")
            heap.add(model, "model")
            heap.add(world, "world")
            try:
                outcome = compose(Reply, heap, credit=model.credit,
                                  budget=Budget(calls=200))
            except Missing:
                continue
            match = _overlap(_content(_words(outcome.value.text)),
                             _content(_words(sentence)))
            if match >= good_enough:
                _reward(model, outcome.trace, match)
    for page in sorted(root.rglob("*.json")):
        try:
            if page.stat().st_size > max_corpus_bytes:
                continue
            # The stdlib parser is a trusted teaching container here; the
            # journey itself must read the file through composed steps.
            shape = json.loads(page.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        for leaf in list(_leaves(shape, ()))[:4]:
            probes = sorted(_content(_words(leaf)),
                            key=lambda w: (-len(w), w))[:3]
            if len(probes) < 2:
                continue
            heap = Heap("rehearsal")
            heap.add(Prompt(" ".join(probes)), "prompt")
            heap.add(model, "model")
            heap.add(world, "world")
            try:
                outcome = compose(Reply, heap, credit=model.credit,
                                  budget=Budget(calls=640, patience=96))
            except Missing:
                continue
            # Only the exact leaf earns the reward: quoting the raw text
            # teaches nothing about reading it.
            if _words(outcome.value.text) == _words(leaf):
                _reward(model, outcome.trace, 1.0)
