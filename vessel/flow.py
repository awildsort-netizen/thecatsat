"""Capabilities, not a request dispatcher. New annotated Draft producers compete.

The composer discovers all module-local functions, including the fit scorer.
"""
from dataclasses import dataclass, field
import hashlib
import math
import random
import re

from .compose import Fit, Evidence
from .model import Model
from .text import capitalize, sentences
from . import rank, induce
from . import world as regions
from . import memory as episode_memory
from .text import words
from .corpus import Document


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


def situate(request: Request, policy: episode_memory.Policy) -> Prompt:
    selection = episode_memory.select(policy, request.text, request.ledger)
    return Prompt(request.text, selection.history, request.ledger, selection)


def split(document: Document) -> tuple[Document, ...]:
    """Smaller text remains the same kind of usable, source-spanned object."""
    matches = tuple(re.finditer(r"\S.*?(?:[.!?](?=\s)|\n|$)", document.text, re.S))
    if len(matches) <= 1:
        raise ValueError("No smaller sentence regions")
    return tuple(Document(document.path, match.group().strip(), document.material,
                          document.offset + match.start()) for match in matches)


def chunks(document: Document, size: int = 1024) -> tuple[Document, ...]:
    if not 64 <= size <= 4096 or len(document.text) <= size:
        raise ValueError("No smaller bounded character regions")
    return tuple(Document(document.path, document.text[start:start+size], document.material,
                          document.offset + start) for start in range(0, len(document.text), size))


def quote(document: Document) -> Draft:
    if not document.text.strip() or len(document.text.split()) > 96:
        raise ValueError("Text exceeds the bounded response rendering budget")
    return Draft(document.text, (document.path,), document.material)


def combine(first: Document, second: Document) -> Draft:
    if first.text == second.text:
        raise ValueError("Combining needs distinct material")
    if len((first.text + second.text).split()) > 96:
        raise ValueError("Combined text exceeds the bounded response rendering budget")
    distinct = tuple(dict.fromkeys(sentence for document in (first, second) for sentence in sentences(document.text)))
    sources = tuple(dict.fromkeys((first.path, second.path)))
    material = "\n".join(dict.fromkeys(value for value in (first.material, second.material) if value))
    return Draft(" ".join(distinct), sources, material)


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


def realizations(prompt: Prompt, model: Model) -> tuple[induce.Realization, ...]:
    items = induce.apply(model.rules, prompt.text, prompt.history)
    if not items:
        raise ValueError("No supported induced transformation applies")
    return items


def realize(realization: induce.Realization) -> Draft:
    return Draft(realization.text, (realization.rule,))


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


def _measurement_cache(heap, model, prompt):
    if heap is None:
        return None
    references = tuple((index, heap.nodes[index].revision)
                       for index in heap.by_identity.get(id(model), {}))
    revision = id(model), references
    situation = prompt.text, prompt.history, prompt.ledger
    memo = getattr(heap, "_rank_measurements", None)
    if memo is None or memo["revision"] != revision:
        memo = {"revision": revision, "situation": situation, "prepared": rank.prepare(model.pairs),
                "measurements": {}, "evidence": {}}
        heap._rank_measurements = memo
    elif memo["situation"] != situation:
        memo["situation"] = situation
        memo["measurements"].clear()
        memo["evidence"].clear()
    return memo


def response_fit(fit: Fit) -> Evidence:
    if not isinstance(fit.value, (Draft, Document)):
        return Evidence(0, "neutral")
    model, prompt = fit.context.find(Model), fit.context.find(Prompt)
    if not isinstance(model, Model) or not isinstance(prompt, Prompt):
        return Evidence(0, "no conversation context")
    # Pure measurements are memoized only within the current heap situation.
    # The typed reads above always run, including on hits, so the composer still
    # records every contextual dependency and can invalidate its products.
    memo = _measurement_cache(getattr(fit.context, "heap", None), model, prompt)
    text = fit.value.text
    key = text, fit.value.material
    if memo is not None and key in memo["evidence"]:
        return memo["evidence"][key]
    measurements = rank.features(model.pairs, prompt.text, prompt.history, text, model.language, model.rules, fit.value.material,
                                 ledger=prompt.ledger, _cache=memo["measurements"] if memo is not None else None,
                                 _prepared=memo["prepared"] if memo is not None else None)
    score = rank.score(model.ranking, measurements)
    evidence = Evidence(score, rank.describe(model.ranking, measurements))
    if memo is not None and len(memo["evidence"]) < 1024:
        memo["evidence"][key] = evidence
    return evidence
