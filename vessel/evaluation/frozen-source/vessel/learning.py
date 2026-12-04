"""Discoverable learning capabilities over a corpus heap.

Each function requests its own typed inputs. Nothing here invokes another
capability or prescribes training order; ordinary type availability enables it.
Typed wrappers keep unrelated dictionaries from becoming interchangeable state.
"""
from __future__ import annotations

from collections import defaultdict, Counter
from dataclasses import dataclass
import json
from pathlib import Path

from .corpus import Corpus, Document
from .model import Model, Pair
from . import induce, language, rank
from .text import tokenize, sentences, words


@dataclass(frozen=True)
class Lessons:
    documents: tuple[Document, ...]
    pairs: tuple[Pair, ...]
    plain: tuple[Pair, ...]
    roots: tuple[str, ...]


@dataclass(frozen=True)
class Syntax:
    rules: tuple[induce.Rule, ...]


@dataclass(frozen=True)
class Tokens:
    language: language.Language


@dataclass(frozen=True)
class Statistics:
    transitions: dict[tuple[str, ...], dict[str, float]]
    associations: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Preferences:
    ranking: dict[str, float]


def lessons(corpus: Corpus) -> Lessons:
    """Interpret bounded, already-permitted file data; never execute it."""
    documents, pairs, plain = [], [], []
    for document in corpus.documents:
        if Path(document.path).suffix.lower() == ".jsonl":
            for number, line in enumerate(document.text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row["user"], str) or not isinstance(row["assistant"], str):
                        raise TypeError("user and assistant must be strings")
                    history = row.get("history", [])
                    if not isinstance(history, list) or len(history) % 2 or not all(isinstance(t, str) for t in history):
                        raise TypeError("history must be an even-length list of alternating user/assistant strings")
                    pairs.append(Pair(row["user"], row["assistant"], tuple(history)))
                    documents.append(Document(f"{document.path}:{number}", row["assistant"]))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{document.path}:{number}: invalid conversation: {exc}") from exc
        else:
            documents.append(document)
            plain.extend(Pair("", sentence) for sentence in sentences(document.text))
    return Lessons(tuple(documents), tuple(pairs), tuple(plain), corpus.roots)


def syntax(lessons: Lessons) -> Syntax:
    return Syntax(induce.fit(lessons.pairs))


def tokens(lessons: Lessons) -> Tokens:
    return Tokens(language.fit(lessons.pairs + lessons.plain))


def statistics(lessons: Lessons) -> Statistics:
    """Legacy backoff counts remain available as another learned object."""
    transitions, associations = defaultdict(Counter), defaultdict(Counter)
    for document in lessons.documents:
        for sentence in sentences(document.text):
            sequence = ["<s>"] + tokenize(sentence) + ["</s>"]
            for index in range(1, len(sequence)):
                for length in range(min(2, index) + 1):
                    prefix = tuple(sequence[index-length:index]) if length else ()
                    transitions[prefix][sequence[index]] += 1
    for pair in lessons.pairs:
        for word in set(words(pair.user)):
            associations[word].update(words(pair.assistant))
    return Statistics({key: dict(value) for key, value in transitions.items()},
                      {key: dict(value) for key, value in associations.items()})


def preferences(lessons: Lessons, syntax: Syntax, tokens: Tokens) -> Preferences:
    # Plain sentences teach direct evidence compatibility by reconstruction;
    # no intent labels or invented questions are assigned to them.
    evidence = tuple(Pair(pair.assistant, pair.assistant) for pair in lessons.plain)
    return Preferences(rank.fit(lessons.pairs + evidence, tokens.language, syntax.rules))


def trained_model(lessons: Lessons, syntax: Syntax, tokens: Tokens,
                  statistics: Statistics, preferences: Preferences) -> Model:
    return Model(lessons.documents, lessons.pairs, statistics.transitions,
                 statistics.associations, {}, lessons.roots, tokens.language,
                 preferences.ranking, syntax.rules)
