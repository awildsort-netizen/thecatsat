"""Capabilities, not a request dispatcher. New annotated Draft producers compete.

The composer discovers all module-local functions, including the fit scorer.
"""
from dataclasses import dataclass, field
import hashlib
import math
import random

from .compose import Fit, Evidence
from .model import Model
from .text import capitalize, sentences
from . import rank, induce
from . import world as regions
from . import memory as episode_memory
from .text import words


@dataclass(frozen=True)
class Request:
    text: str
    ledger: tuple[str, ...] = ()


@dataclass(frozen=True)
class Prompt:
    text: str
    history: tuple[str, ...] = ()
    ledger: tuple[str, ...] = ()
    selection: episode_memory.Selection | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Passages:
    items: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class EvidenceField:
    items: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True)
class Draft:
    text: str
    sources: tuple[str, ...] = ()
    material: str = ""


@dataclass(frozen=True)
class Utterance:
    tokens: tuple[str, ...]
    ended: bool = False
    branch: int = 0
    logprob: float = 0.0


@dataclass(frozen=True)
class Realizations:
    items: tuple[induce.Realization, ...]


def situate(request: Request, policy: episode_memory.Policy) -> Prompt:
    selection = episode_memory.select(policy, request.text, request.ledger)
    return Prompt(request.text, selection.history, request.ledger, selection)


def evidence(prompt: Prompt, model: Model) -> EvidenceField:
    options = [(unit, document.path) for document in model.documents
               for unit in dict.fromkeys(sentences(document.text) +
                   ([document.text.strip()] if len(document.text.split()) <= 96 else []))]
    def support(text):
        measurements = rank.features(model.pairs, prompt.text, prompt.history, text, model.language, model.rules,
                                     ledger=prompt.ledger)
        return rank.score(model.ranking, measurements)
    scored = [(text, path, support(text)) for text, path in options]
    scored.sort(key=lambda item: (-item[2], item[1], item[0]))
    if not options:
        raise ValueError("No permitted text")
    return EvidenceField(tuple(scored))


def passages(evidence: EvidenceField, limit: int = 3) -> Passages:
    return Passages(tuple((text, path) for text, path, _ in evidence.items[:max(1, limit)]))


def quote(passages: Passages) -> Draft:
    sentence, path = passages.items[0]
    return Draft(sentence, (path,))


def combine(passages: Passages) -> Draft:
    if len(passages.items) < 2:
        raise ValueError("Combining needs two passages")
    # A new utterance assembled from separate evidence, not a stored dialogue.
    distinct = tuple(dict.fromkeys(sentence for text, _ in passages.items[:2] for sentence in sentences(text)))
    return Draft(" ".join(distinct), tuple(dict.fromkeys(path for _, path in passages.items[:2])))


def begin(prompt: Prompt, model: Model) -> Utterance:
    if not model.transitions:
        raise ValueError("Empty language model; train on readable text first")
    return Utterance(("<s>",))


def sample(prompt: Prompt, model: Model) -> Utterance:
    if not model.transitions:
        raise ValueError("Empty language model")
    return Utterance(("<s>",), branch=1)


def world(model: Model, prompt: Prompt) -> regions.World:
    # This is a fresh observation situation per turn, not an eagerly crawled
    # index. The prompt dependency makes revisiting explicit after a heap update.
    if not prompt.text.strip():
        raise ValueError("A world visit needs a current request")
    return regions.World(model.roots)


def compass(model: Model, prompt: Prompt) -> regions.Compass:
    matches = rank.neighbours(model.pairs, prompt.text, prompt.history)
    weights = rank.idf([pair.assistant for pair in model.pairs])
    affinities = {}
    for pair, match in zip(model.pairs, matches):
        for word in set(words(pair.assistant)):
            affinities[word] = affinities.get(word, 0) + match * weights.get(word, 1)
    total = max(1, sum(affinities.values()))
    return regions.Compass(prompt.text, {word: value/total for word, value in affinities.items()})


def file_draft(view: regions.DocumentView, prompt: Prompt, model: Model) -> Draft:
    if view.document is None:
        raise ValueError("; ".join(view.errors))
    options = sentences(view.document.text)
    if not options:
        raise ValueError("Discovered file contains no text")
    text = max(options, key=lambda candidate: rank.score(model.ranking,
        rank.features(model.pairs, prompt.text, prompt.history, candidate, model.language, model.rules, candidate,
                      ledger=prompt.ledger)))
    return Draft(text, (view.document.path,) + view.trail, text)


def realizations(prompt: Prompt, model: Model) -> Realizations:
    items = induce.apply(model.rules, prompt.text, prompt.history)
    if not items:
        raise ValueError("No supported induced transformation applies")
    return Realizations(items)


def realize(realizations: Realizations) -> Draft:
    # Rule ambiguity is exposed, not silently resolved by declaration order.
    texts = {item.text for item in realizations.items}
    if len(texts) != 1:
        raise ValueError("Induced transformations disagree")
    return Draft(next(iter(texts)), tuple(item.rule for item in realizations.items))


def extend(utterance: Utterance, model: Model, prompt: Prompt, seed: int = 7, max_words: int = 32) -> Utterance:
    if utterance.ended:
        return utterance  # General ancestor-state detection reports this fixed point.
    counts = model.distribution(utterance.tokens, prompt.text, prompt.history)
    if not counts:
        return Utterance(utterance.tokens, True, utterance.branch, utterance.logprob)
    # Each state gets a deterministic local PRNG. Exploring alternatives cannot
    # consume a global RNG and silently change another branch's output.
    digest = hashlib.sha256(repr((seed, utterance.tokens)).encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    choices = sorted(counts)
    token = (rng.choices(choices, weights=[counts[t] for t in choices])[0] if utterance.branch
             else max(choices, key=lambda t: counts[t]))
    ended = token == "</s>" or len(utterance.tokens) >= max_words
    logprob = utterance.logprob + math.log(max(1e-10, counts[token] / sum(counts.values())))
    return Utterance(utterance.tokens if token == "</s>" else utterance.tokens + (token,), ended,
                     utterance.branch, logprob)


def finish(utterance: Utterance) -> Draft:
    if not utterance.ended:
        raise ValueError("Continuation is not complete")
    text = " ".join(t for t in utterance.tokens if t != "<s>")
    for punctuation in ".,!?:;":
        text = text.replace(" " + punctuation, punctuation)
    if not text:
        raise ValueError("Empty continuation")
    text = text.replace(" i ", " I ").replace("i'", "I'")
    return Draft(capitalize(text))


def respond(draft: Draft) -> str:
    if not draft.text.strip():
        raise ValueError("Empty response")
    return draft.text


def response_fit(fit: Fit) -> Evidence:
    if not isinstance(fit.value, Draft):
        return Evidence(0, "neutral")
    model, prompt = fit.context.find(Model), fit.context.find(Prompt)
    if not isinstance(model, Model) or not isinstance(prompt, Prompt):
        return Evidence(0, "no conversation context")
    text = fit.value.text
    measurements = rank.features(model.pairs, prompt.text, prompt.history, text, model.language, model.rules, fit.value.material,
                                 ledger=prompt.ledger)
    score = rank.score(model.ranking, measurements)
    return Evidence(score, rank.describe(model.ranking, measurements))
