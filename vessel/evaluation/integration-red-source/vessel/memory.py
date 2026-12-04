"""Outcome-trained retention and recall of bounded conversational episodes.

The raw ledger is an audit source, not active context. Which two-turn episodes
remain useful, and which one supplies context now, are separate learned choices.
Supervision comes from executable, history-sensitive induced rules reproducing
teaching outcomes. No fact names, conversational intents or question templates
are supplied here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

from . import induce
from .text import tokenize, words


@dataclass(frozen=True)
class Episode:
    query: str
    history: tuple[str, ...]
    expected: str
    kind: str
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Policy:
    retention: dict[str, float]
    recall: dict[str, float]
    rules: tuple[induce.Rule, ...] = field(repr=False)
    probes: tuple[str, ...] = ()
    episodes: tuple[Episode, ...] = field(default=(), repr=False)
    max_retained: int = 8
    max_pairs: int = 128


@dataclass(frozen=True)
class Decision:
    index: int
    keep: float
    recall: float
    retained: bool
    selected: bool
    keep_components: tuple[tuple[str, float], ...]
    recall_components: tuple[tuple[str, float], ...]
    elapsed_pairs: int = 0


@dataclass(frozen=True)
class Selection:
    history: tuple[str, ...]
    retained_indices: tuple[int, ...]
    chosen_index: int | None
    decisions: tuple[Decision, ...]


def _canonical(text):
    return tuple(tokenize(text.replace("’", "'")))


def _terms(text):
    tokens = words(text.replace("’", "'"))
    return set(tokens) | {a + " " + b for a, b in zip(tokens, tokens[1:])}


def _windows(history):
    return tuple(tuple(history[i:i+2]) for i in range(0, len(history)-1, 2))


def _outcomes(rules, query, window):
    return tuple(result.text for result in induce.apply(rules, query, window))


def _supports(rules, query, window, expected):
    return any(_canonical(text) == _canonical(expected) for text in _outcomes(rules, query, window))


def _intrinsic(window, rules, probes):
    result = {"bias": 1.}
    for role, text in zip(("user", "assistant"), window):
        terms = sorted(_terms(text))[:64]
        scale = 1/math.sqrt(max(1, len(terms)))
        result.update({role + "/" + term: scale for term in terms})
    result["affordances"] = sum(bool(_outcomes(rules, query, window)) for query in probes) / max(1, len(probes))
    return result


def _recall(query, window, age, keep, rules):
    query_terms = sorted(_terms(query))[:64]
    result = {"bias": 1., "relative_age": math.log1p(age), "keep_utility": keep,
              "executable": float(bool(_outcomes(rules, query, window)))}
    for role, text in zip(("user", "assistant"), window):
        terms = sorted(_terms(text))[:64]
        scale = 1/math.sqrt(max(1, len(query_terms)*len(terms)))
        for left in query_terms:
            for right in terms:
                result[role + "/" + left + "\x1f" + right] = scale
    return result


def _dot(weights, features):
    return sum(weights.get(key, 0)*value for key, value in features.items())


def _train(observations, comparisons=(), *, seed=7):
    if not observations:
        return {}
    rng, weights = random.Random(seed), {}
    positives = sum(label for _, label in observations)
    negatives = len(observations)-positives
    rows = [(features, label, len(observations)/(2*max(1, positives if label else negatives)))
            for features, label in observations]
    contrasts = list(comparisons)
    for epoch in range(65):
        rate = .18/(1+epoch/25)
        rng.shuffle(rows)
        for features, label, balance in rows:
            logit = max(-30, min(30, _dot(weights, features)))
            gradient = (label-1/(1+math.exp(-logit))) * balance
            for key, value in features.items():
                old = weights.get(key, 0)
                weights[key] = old + rate*(gradient*value-.002*old)
        rng.shuffle(contrasts)
        for difference in contrasts:
            logit = max(-30, min(30, _dot(weights, difference)))
            gradient = 1/(1+math.exp(logit))
            for key, value in difference.items():
                old = weights.get(key, 0)
                weights[key] = old + rate*(gradient*value-.002*old)
    return weights


def _difference(left, right):
    return {key: left.get(key, 0)-right.get(key, 0) for key in sorted(left.keys() | right.keys())
            if left.get(key, 0) != right.get(key, 0)}


def fit(pairs, rules, *, seed=7, max_retained=8, max_pairs=128) -> Policy:
    """Learn from existing outcomes and log derived delay/correction episodes."""
    if min(max_retained, max_pairs) < 1:
        raise ValueError("Memory bounds must be positive")
    pairs = tuple(pairs)
    rules = tuple(rule for rule in rules if rule.history_size)
    probes = tuple(dict.fromkeys(pair.user for pair in pairs if getattr(pair, "history", ())))
    catalog, bases, useful = {}, [], set()
    for index, pair in enumerate(pairs):
        catalog.setdefault((pair.user, pair.assistant), index)
        history = tuple(getattr(pair, "history", ()))
        for window in _windows(history):
            catalog.setdefault(window, index)
        if history:
            episode = Episode(pair.user, history, pair.assistant, "teaching", (index,))
            bases.append(episode)
            useful.update(window for window in _windows(history) if _supports(rules, pair.user, window, pair.assistant))
    # A positive retention label requires a successful outcome in a window that
    # was actually present in its teaching episode, not an invented association.
    observations = [(_intrinsic(window, rules, probes), int(window in useful)) for window in catalog]
    retention = _train(observations, seed=seed)
    distractors = [(window, source) for window, source in catalog.items() if window not in useful]
    episodes = list(bases)
    for index, episode in enumerate(bases):
        faithful = any(_supports(rules, episode.query, window, episode.expected) for window in _windows(episode.history))
        if not faithful:
            continue
        if distractors:
            window, source = distractors[index % len(distractors)]
            episodes.append(Episode(episode.query, episode.history+window, episode.expected,
                                    "delay", episode.sources+(source,)))
            episodes.append(Episode(episode.query, window+episode.history, episode.expected,
                                    "preceding-distractor", (source,)+episode.sources))
        older = next((other for other in bases if _canonical(other.query) == _canonical(episode.query)
                      and _canonical(other.expected) != _canonical(episode.expected)
                      and any(_supports(rules, other.query, window, other.expected) for window in _windows(other.history))), None)
        if older is not None:
            history = older.history+episode.history
            episodes.append(Episode(episode.query, history, episode.expected, "latest-relevant-value", older.sources+episode.sources))
            if distractors:
                window, source = distractors[index % len(distractors)]
                episodes.append(Episode(episode.query, history+window, episode.expected,
                                        "latest-relevant-value-and-delay", older.sources+episode.sources+(source,)))
    # Current turns demonstrated without history are negative recall evidence;
    # they must not automatically drag an earlier retained episode into context.
    for index, pair in enumerate(pairs):
        if not getattr(pair, "history", ()) and useful:
            window = sorted(useful)[index % len(useful)]
            episodes.append(Episode(pair.user, window, pair.assistant, "no-demonstrated-recall", (index,)))
    recall_rows, comparisons = [], []
    for episode in episodes[:512]:
        windows = _windows(episode.history)
        applicable = [bool(_outcomes(rules, episode.query, window)) for window in windows]
        entries = []
        for index, window in enumerate(windows):
            intrinsic = _intrinsic(window, rules, probes)
            # Recency is relational: intervening unrelated filler does not make
            # an otherwise useful memory less near. Newer executable contexts
            # are competitors; outcomes teach whether that matters.
            features = _recall(episode.query, window, sum(applicable[index+1:]), _dot(retention, intrinsic), rules)
            label = int(_supports(rules, episode.query, window, episode.expected))
            recall_rows.append((features, label))
            entries.append((features, label))
        for positive, label in entries:
            if label:
                comparisons.extend(_difference(positive, negative) for negative, bad in entries if not bad)
    recall = _train(recall_rows, comparisons, seed=seed+1)
    return Policy(retention, recall, rules, probes, tuple(episodes[:512]), max_retained, max_pairs)


def _components(weights, features):
    return tuple((key.replace("\x1f", "→"), value) for _, key, value in
                 sorted((abs(weights.get(key, 0)*value), key, weights.get(key, 0)*value)
                        for key, value in features.items())[-5:][::-1] if value)


def select(policy: Policy, query: str, history) -> Selection:
    """Choose active context from a bounded ledger; never mutate the ledger."""
    history = tuple(history)
    if len(history) % 2:
        raise ValueError("The memory ledger needs complete user/assistant pairs")
    windows = _windows(history)
    offset = max(0, len(windows)-policy.max_pairs)
    applicable = {index: bool(_outcomes(policy.rules, query, windows[index])) for index in range(offset, len(windows))}
    entries = []
    for index in range(offset, len(windows)):
        intrinsic = _intrinsic(windows[index], policy.rules, policy.probes)
        keep = _dot(policy.retention, intrinsic)
        features = _recall(query, windows[index], sum(applicable[i] for i in range(index+1, len(windows))), keep, policy.rules)
        entries.append((index, keep, _dot(policy.recall, features), intrinsic, features))
    retained = sorted((entry for entry in entries if entry[1] > 0), key=lambda entry: (-entry[1], -entry[0]))[:policy.max_retained]
    retained_ids = {entry[0] for entry in retained}
    eligible = [entry for entry in retained if entry[2] > 0]
    chosen = max(eligible, key=lambda entry: (entry[2], entry[0]))[0] if eligible else None
    decisions = tuple(Decision(index, keep, recall, index in retained_ids, index == chosen,
                               _components(policy.retention, intrinsic), _components(policy.recall, features), len(windows)-1-index)
                      for index, keep, recall, intrinsic, features in entries)
    return Selection(windows[chosen] if chosen is not None else (), tuple(sorted(retained_ids)), chosen, decisions)


def encode(policy):
    if policy is None:
        return None
    return {"retention": policy.retention, "recall": policy.recall, "rules": induce.encode(policy.rules),
            "probes": list(policy.probes), "episodes": [{"query": e.query, "history": list(e.history),
                "expected": e.expected, "kind": e.kind, "sources": list(e.sources)} for e in policy.episodes],
            "max_retained": policy.max_retained, "max_pairs": policy.max_pairs}


def decode(data):
    if data is None:
        return None
    if min(int(data["max_retained"]), int(data["max_pairs"])) < 1:
        raise ValueError("Memory bounds must be positive")
    return Policy(data["retention"], data["recall"], induce.decode(data["rules"]), tuple(data["probes"]),
                  tuple(Episode(e["query"], tuple(e["history"]), e["expected"], e["kind"], tuple(e["sources"]))
                        for e in data["episodes"]), int(data["max_retained"]), int(data["max_pairs"]))
