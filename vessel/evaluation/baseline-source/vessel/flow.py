"""Capabilities, not a request dispatcher. New annotated Draft producers compete.

The composer discovers all module-local functions, including the fit scorer.
"""
from dataclasses import dataclass
from collections import Counter
import hashlib
import math
import random

from .compose import Fit, Evidence
from .model import Model
from .text import tokenize, words, capitalize, sentences


@dataclass(frozen=True)
class Prompt:
    text: str
    history: tuple[str, ...] = ()


@dataclass(frozen=True)
class Passages:
    items: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Draft:
    text: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Utterance:
    tokens: tuple[str, ...]
    ended: bool = False


_STOP = set("a an the is are was were do does can could would should you me i it to of in on for and or what how tell about please this that".split())


def _topic(text):
    return set(words(text)) - _STOP


def _overlap(left, right):
    a, b = _topic(left), _topic(right)
    return len(a & b) / max(1, len(a))


def passages(prompt: Prompt, model: Model, limit: int = 3) -> Passages:
    query = prompt.text + " " + " ".join(prompt.history[-2:])
    options = [(sentence, document.path) for document in model.documents for sentence in sentences(document.text)]
    options.sort(key=lambda item: (-_overlap(query, item[0]), item[1], item[0]))
    selected = [item for item in options if _overlap(query, item[0]) > 0]
    if not selected:
        # Learned prompt/response association supplies a different similarity
        # surface, e.g. a greeting need not share words with its answer.
        associated = Counter()
        for token in words(prompt.text):
            associated.update(model.associations.get(token, {}))
        options.sort(key=lambda item: -sum(associated[w] for w in words(item[0])))
        selected = [item for item in options if any(associated[w] for w in words(item[0]))]
    if not selected:
        raise ValueError("No relevant passages or learned associations")
    return Passages(tuple(selected[:max(1, limit)]))


def quote(passages: Passages) -> Draft:
    sentence, path = passages.items[0]
    return Draft(sentence, (path,))


def combine(passages: Passages) -> Draft:
    if len(passages.items) < 2:
        raise ValueError("Combining needs two passages")
    # A new utterance assembled from separate evidence, not a stored dialogue.
    distinct = tuple(dict.fromkeys(sentence for sentence, _ in passages.items))[:2]
    return Draft(" ".join(distinct), tuple(dict.fromkeys(path for _, path in passages.items[:2])))


def begin(prompt: Prompt, model: Model) -> Utterance:
    if not model.transitions:
        raise ValueError("Empty language model; train on readable text first")
    return Utterance(("<s>",))


def extend(utterance: Utterance, model: Model, prompt: Prompt, seed: int = 7, max_words: int = 32) -> Utterance:
    if utterance.ended:
        return utterance  # General ancestor-state detection reports this fixed point.
    counts = model.distribution(utterance.tokens, prompt.text + " " + " ".join(prompt.history[-2:]))
    if not counts:
        return Utterance(utterance.tokens, True)
    # Each state gets a deterministic local PRNG. Exploring alternatives cannot
    # consume a global RNG and silently change another branch's output.
    digest = hashlib.sha256(repr((seed, utterance.tokens)).encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    choices = sorted(counts)
    token = rng.choices(choices, weights=[counts[t] for t in choices])[0]
    ended = token == "</s>" or len(utterance.tokens) >= max_words
    return Utterance(utterance.tokens if token == "</s>" else utterance.tokens + (token,), ended)


def finish(utterance: Utterance) -> Draft:
    if not utterance.ended:
        raise ValueError("Continuation is not complete")
    text = " ".join(t for t in utterance.tokens if t != "<s>")
    for punctuation in ".,!?:;":
        text = text.replace(" " + punctuation, punctuation)
    if not text:
        raise ValueError("Empty continuation")
    return Draft(capitalize(text))


def respond(draft: Draft) -> str:
    if not draft.text.strip():
        raise ValueError("Empty response")
    return draft.text


def response_fit(fit: Fit) -> Evidence:
    if not isinstance(fit.value, Draft):
        return Evidence(0, "neutral")
    model, prompt = fit.context.get("model"), fit.context.get("prompt")
    if not isinstance(model, Model) or not isinstance(prompt, Prompt):
        return Evidence(0, "no conversation context")
    text = fit.value.text
    relevance = _overlap(prompt.text, text)
    association = Counter()
    for word in words(prompt.text):
        association.update(model.associations.get(word, {}))
    learned = sum(math.log1p(association[w]) for w in words(text)) / max(1, len(words(text)))
    fluency = max(-8, model.likelihood(text)) / 8
    unique = len(set(words(text))) / max(1, len(words(text)))
    score = 5 * relevance + learned + fluency + .25 * unique - .004 * len(words(text))
    return Evidence(score, f"response relevance={relevance:.3f}, learned={learned:.3f}, fluency={fluency:.3f}")
