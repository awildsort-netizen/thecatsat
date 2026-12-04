"""Sparse conditional token learning with hierarchical softmax.

No intent categories or response strings live here. The same token predictor
learns all teaching pairs; prompt, history and output-prefix features have their
own learned weights. A balanced binary vocabulary tree keeps training local and
requires only the standard library.
"""
from collections import Counter
from dataclasses import dataclass, field
import math
import random

from .text import words, tokenize, lexemes


def features(prompt, history=(), prefix=()):
    result = {"bias": 1.0}
    for role, text in (("u", prompt), ("hu", history[-2] if len(history) >= 2 else ""),
                       ("ha", history[-1] if history else "")):
        tokens = words(text.replace("’", "'"))
        entries = set(lexemes(text)) | {a + " " + b for a, b in zip(tokens, tokens[1:])}
        # Binary presence gives a rare discriminating word the same opportunity
        # to learn as an output-prefix feature. Length averaging washed such
        # evidence out in short, sparse teaching corpora.
        result.update({role + ":" + entry: 1.0 for entry in sorted(entries)})
    if prefix:
        result["p1:" + prefix[-1]] = 1.0
        result["p2:" + " ".join(prefix[-2:])] = 1.0
    return result


def _paths(size):
    result = {}
    def visit(start, end, path):
        if end - start == 1:
            result[start] = path
            return
        middle = (start + end) // 2
        node = (start, end)
        visit(start, middle, path + ((node, 0),))
        visit(middle, end, path + ((node, 1),))
    if size:
        visit(0, size, ())
    return result


def _sigmoid(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


@dataclass(frozen=True)
class Language:
    vocabulary: tuple[str, ...]
    weights: dict[tuple[int, int], dict[str, float]] = field(repr=False)
    copy_rate: float = 0.0

    def _copies(self, prompt, history, source=""):
        counts = Counter(words(" ".join((prompt, source) + tuple(history[-2:]))))
        total = sum(counts.values())
        return {token: count/total for token, count in counts.items()} if total else {}

    def distribution(self, prefix, prompt="", history=()):
        feature = features(prompt, history, prefix)
        decisions = {node: _sigmoid(sum(weight.get(k, 0) * v for k, v in feature.items()))
                     for node, weight in self.weights.items()}
        result = {}
        for i, path in _paths(len(self.vocabulary)).items():
            probability = 1.0
            for node, decision in path:
                p = decisions.get(node, .5)
                probability *= p if decision else 1 - p
            result[self.vocabulary[i]] = probability
        copies = self._copies(prompt, history)
        if copies:
            result = {t: (1-self.copy_rate) * result.get(t, 0) + self.copy_rate * copies.get(t, 0)
                      for t in set(result) | set(copies)}
        return result

    def likelihood(self, text, prompt="", history=(), source=""):
        tokens = ["<s>"] + tokenize(text.replace("’", "'")) + ["</s>"]
        paths = _paths(len(self.vocabulary))
        indices = {t: i for i, t in enumerate(self.vocabulary)}
        copies = self._copies(prompt, history, source)
        total = 0.0
        for i in range(1, len(tokens)):
            feature = features(prompt, history, tokens[:i])
            logp = 0.0
            for node, decision in paths[indices[tokens[i]]] if tokens[i] in indices else ():
                weight = self.weights.get(node, {})
                probability = _sigmoid(sum(weight.get(k, 0) * v for k, v in feature.items()))
                logp += math.log(max(1e-8, probability if decision else 1-probability))
            probability = math.exp(logp) if tokens[i] in indices else 1e-8
            if copies:
                probability = (1-self.copy_rate)*probability + self.copy_rate*copies.get(tokens[i], 0)
            total += math.log(max(1e-8, probability))
        return total / max(1, len(tokens)-1)


def fit(pairs, *, epochs=45, seed=7):
    vocabulary = sorted({t for pair in pairs for t in tokenize(pair.assistant.replace("’", "'"))} | {"</s>"})
    indices = {word: i for i, word in enumerate(vocabulary)}
    paths = _paths(len(vocabulary))
    observations = []
    for pair in pairs:
        tokens = ["<s>"] + tokenize(pair.assistant.replace("’", "'")) + ["</s>"]
        for i in range(1, len(tokens)):
            observations.append((features(pair.user, getattr(pair, "history", ()), tokens[:i]), paths[indices[tokens[i]]]))
    weights = {}
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(observations)
        rate = .22 / (1 + epoch / 15)
        for feature, path in observations:
            # Context-feature dropout discourages memorizing one entire input
            # phrase and teaches partial evidence to work in new combinations.
            active = {k: v for k, v in feature.items()
                      if not k.startswith(("u:", "hu:", "ha:")) or rng.random() >= .25}
            for node, desired in path:
                vector = weights.setdefault(node, {})
                prediction = _sigmoid(sum(vector.get(k, 0) * v for k, v in active.items()))
                gradient = desired - prediction
                for key, value in active.items():
                    old = vector.get(key, 0)
                    vector[key] = old + rate * (gradient * value - .0002 * old)
    copied = total = 0
    for pair in pairs:
        source = set(words(" ".join((pair.user,) + tuple(getattr(pair, "history", ())[-2:]))))
        target = words(pair.assistant)
        copied += sum(token in source for token in target)
        total += len(target)
    # A smoothed rate keeps EOS reachable even for pure copying lessons.
    return Language(tuple(vocabulary), weights, (copied+.5)/(total+1))


def encode(language):
    if language is None:
        return None
    return {"vocabulary": list(language.vocabulary), "copy_rate": language.copy_rate,
            "weights": [[list(node), values] for node, values in sorted(language.weights.items())]}


def decode(data):
    if data is None:
        return None
    return Language(tuple(data["vocabulary"]), {tuple(node): values for node, values in data["weights"]}, data.get("copy_rate",0))
