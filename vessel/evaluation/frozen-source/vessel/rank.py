"""Pairwise preference learning over generic candidate evidence.

Features are measurements, not intent decisions. Their weights are fitted from
teaching replies versus other available replies; response literals are data.
"""
from collections import Counter
import math
import random

from .text import words, sentences, tokenize, lexemes
from . import induce


def _terms(text):
    tokens = words(text.replace("’", "'"))
    return set(lexemes(text)) | {a + " " + b for a, b in zip(tokens, tokens[1:])}


def idf(texts):
    counts = Counter(t for text in texts for t in _terms(text))
    return {t: math.log(1 + len(texts) / (1 + count)) for t, count in counts.items()}


def similarity(left, right, weights):
    a, b = _terms(left), _terms(right)
    common = sum(weights.get(t, 1) ** 2 for t in a & b)
    norm = math.sqrt(sum(weights.get(t, 1)**2 for t in a) * sum(weights.get(t, 1)**2 for t in b))
    return common / max(1e-8, norm)


def neighbours(pairs, prompt, history=()):
    weights = idf([p.user for p in pairs])
    result = []
    for pair in pairs:
        match = similarity(prompt, pair.user, weights)
        if getattr(pair, "history", ()):
            context = similarity(" ".join(history[-2:]), " ".join(pair.history[-2:]), weights)
            match *= context
        result.append(match)
    return result


def features(pairs, prompt, history, text, language=None, rules=(), source=""):
    weights = idf([p.user for p in pairs])
    matches = neighbours(pairs, prompt, history)
    support = max((match * max(similarity(text, reply, weights) for reply in [pair.assistant] + sentences(pair.assistant))
                   for pair, match in zip(pairs, matches)), default=0)
    repeated = max((similarity(text, old, weights) for old in history[1::2][-3:]), default=0)
    licensed = float(any(tokenize(text.replace("’", "'")) == tokenize(realization.text.replace("’", "'"))
                         for realization in induce.apply(rules, prompt, history)))
    result = {"paired_support": support, "input_overlap": similarity(prompt, text, weights),
              "repeat": repeated, "length": math.log1p(len(words(text))) / 4,
              "induced_support": licensed}
    if language is not None:
        conditional = language.likelihood(text, prompt, history, source)
        marginal = language.likelihood(text)
        result.update({"conditional": conditional / 8, "information_gain": (conditional-marginal) / 8})
    return result


def fit(pairs, language=None, rules=(), *, seed=7):
    if not pairs:
        return {}
    replies = sorted({text for p in pairs for text in [p.assistant] + sentences(p.assistant)})
    reply_idf = idf(replies)
    rng = random.Random(seed)
    comparisons = []
    for index, pair in enumerate(pairs):
        # The target lesson must not supply its own nearest-response evidence.
        # Predict it from the other lessons, just as a fresh input must be.
        references = pairs[:index] + pairs[index+1:]
        # Rules are parameters learned jointly from >=2 consistent lessons, not
        # intact-response nearest neighbours. Their positive teaching outcomes
        # remain training evidence even at the minimum two-example boundary.
        positive = features(references, pair.user, pair.history, pair.assistant, language, rules)
        negatives = [text for text in replies if text not in pair.assistant]
        # Nearby wrong replies expose binding and contextual errors that random,
        # unrelated negatives would make invisible to the learning objective.
        near = sorted(negatives, key=lambda text: -similarity(pair.assistant, text, reply_idf))[:4]
        splices = [pair.assistant + " " + text for text in rng.sample(negatives, min(2, len(negatives)))]
        incomplete = sentences(pair.assistant) if len(sentences(pair.assistant)) > 1 else []
        echoes = [pair.user] if tokenize(pair.user) != tokenize(pair.assistant) else []
        for text in near + rng.sample(negatives, min(4, len(negatives))) + splices + incomplete + echoes:
            negative = features(references, pair.user, pair.history, text, language, rules)
            comparisons.append({k: positive[k]-negative[k] for k in positive})
        # General repetition examples use an unrelated current turn; the negative
        # was a valid earlier reply but has no claim to answering the new input.
        if negatives:
            previous = rng.choice(negatives)
            history = ("earlier turn", previous) + pair.history
            positive = features(references, pair.user, history, pair.assistant, language, rules)
            negative = features(references, pair.user, history, previous, language, rules)
            comparisons.append({k: positive[k]-negative[k] for k in positive})
    vector = {}
    for epoch in range(60):
        rng.shuffle(comparisons)
        rate = .15 / (1 + epoch / 20)
        for difference in comparisons:
            dot = sum(vector.get(k, 0) * v for k, v in difference.items())
            error = 1 / (1 + math.exp(min(30, dot)))
            for key, value in difference.items():
                old = vector.get(key, 0)
                vector[key] = old + rate * (error * value - .003 * old)
    return vector


def score(weights, measurements):
    return sum(weights.get(k, 0) * v for k, v in measurements.items())
