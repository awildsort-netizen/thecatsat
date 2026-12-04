"""Bounded denoising situations from already-permitted plain document objects.

The caller supplies teaching material; this module never discovers or opens a
path. Generic masking, deletion and reordering create inputs, while targets
remain literal source sentences. Supported gaps use a nearby source sentence as
earlier user information, without inventing a conversational question or answer.
Provenance is returned separately so generated lessons cannot silently become
human-authored teaching counts or held-out evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import random
import re

from .corpus import Document
from .model import Pair
from .text import sentences
from .text import tokenize
from . import induce


_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", re.UNICODE)
_GAP = "<gap>"
_TEXT_LIMIT = 16384
_UNIT_LIMIT = 64
_TOKEN_LIMIT = 48
_OPERATIONS = ("context_gap", "gap", "drop", "reorder")


@dataclass(frozen=True)
class LessonEvidence:
    source: str
    sentence: int
    operation: str
    withheld: tuple[str, ...] = ()
    context_source: str | None = None
    context_sentence: int | None = None


@dataclass(frozen=True)
class Curriculum:
    pairs: tuple[Pair, ...]
    provenance: tuple[LessonEvidence, ...]
    considered: int = 0


@dataclass(frozen=True)
class BindingCounterfactual:
    query: str
    candidate: str
    supporting_history: tuple[str, ...]
    counterfactual_history: tuple[str, ...]
    operation: str
    source_index: int
    displaced_index: int | None = None
    collection: str = "supplied rank-training sequence"


def binding_counterfactuals(pairs, rules, *, budget=128):
    """Remove or displace support for demonstrated executable outcomes.

    The claim and question remain exactly as taught. The comparison says only
    that the same claim has stronger support in its demonstrated situation than
    after its required context is removed/replaced. No replacement reply is
    invented. Indices refer to the supplied training sequence.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Counterfactual budget must be between zero and 512")
    contextual = tuple(rule for rule in rules if rule.history_size)
    pairs = tuple(pairs)
    result = []
    def supported(pair, history):
        wanted = tokenize(pair.assistant.replace("’", "'"))
        return any(tokenize(item.text.replace("’", "'")) == wanted
                   for item in induce.apply(contextual, pair.user, history))
    for index, pair in enumerate(pairs):
        if not pair.history or not supported(pair, pair.history):
            continue
        result.append(BindingCounterfactual(pair.user, pair.assistant, pair.history, (), "context-removed", index))
        alternatives = []
        for other_index, other in enumerate(pairs):
            if other_index == index:
                continue
            history = tuple(other.history) if other.history else (other.user, other.assistant)
            if history != tuple(pair.history) and not supported(pair, history):
                applicable = bool(induce.apply(contextual, pair.user, history))
                alternatives.append((not applicable, other_index, history))
        # Include a wrong but applicable binding and a structurally unrelated
        # context when available. Both are existing teaching episode objects.
        for unrelated in (False, True):
            match = next((entry for entry in alternatives if entry[0] == unrelated), None)
            if match is not None:
                _, other_index, history = match
                result.append(BindingCounterfactual(pair.user, pair.assistant, pair.history, history,
                    "context-unrelated" if unrelated else "context-displaced", index, other_index))
        if len(result) >= budget:
            break
    return tuple(result[:budget])


@dataclass(frozen=True)
class _Unit:
    document: int
    source: str
    sentence: int
    text: str
    tokens: tuple[str, ...]


def _render(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    return re.sub(r"([(\[{])\s+", r"\1", text)


def _word(token):
    return bool(token) and any(character.isalnum() for character in token)


def _fold(tokens):
    return tuple(token.casefold().replace("’", "'") for token in tokens)


def _units(documents):
    # JSON data and already-extracted dialogue records are not plain facts.
    plain = [document for document in documents
             if PurePosixPath(document.path.split(":", 1)[0]).suffix.lower() not in {".json", ".jsonl"}]
    # Contents rather than source names determine bounded lesson order. Names
    # remain provenance; renaming a file does not teach a different relation.
    plain.sort(key=lambda document: (document.text[:_TEXT_LIMIT], document.path))
    result = []
    for index, document in enumerate(plain[:32]):
        for number, text in enumerate(sentences(document.text[:_TEXT_LIMIT])):
            tokens = tuple(_TOKEN.findall(text))
            if not 3 <= sum(map(_word, tokens)) <= _TOKEN_LIMIT or len(tokens) > _TOKEN_LIMIT or _GAP in text:
                continue
            result.append(_Unit(index, document.path, number, text, tokens))
            if len(result) >= _UNIT_LIMIT:
                return result
    return result


def _spans(tokens):
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + 3) + 1):
            if all(_word(token) for token in tokens[start:end]) and sum(_word(token) for token in tokens[:start] + tokens[end:]) >= 2:
                yield start, end


def _contains(tokens, phrase):
    source, wanted = _fold(tokens), _fold(phrase)
    return any(source[index:index+len(wanted)] == wanted for index in range(len(source)-len(wanted)+1))


def examples(documents: tuple[Document, ...], seed: int = 7, budget: int = 128) -> Curriculum:
    """Generate a deterministic finite curriculum; caller owns corpus policy.

    Per-operation reservoir sampling bounds retained candidates to four times
    the requested budget. At most 32 documents, 64 sentences and 48 tokens per
    sentence participate. Support is local to two neighboring sentences in the
    same supplied document. These are training situations, never evaluation.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Curriculum budget must be between zero and 512")
    if budget == 0:
        return Curriculum((), ())
    rng = random.Random(seed)
    units = _units(documents)
    buckets = {operation: [] for operation in _OPERATIONS}
    counts = {operation: 0 for operation in _OPERATIONS}

    def offer(pair, evidence):
        operation = evidence.operation
        counts[operation] += 1
        bucket = buckets[operation]
        item = pair, evidence
        if len(bucket) < budget:
            bucket.append(item)
        else:
            index = rng.randrange(counts[operation])
            if index < budget:
                bucket[index] = item

    for unit in units:
        nearby = [other for other in units if other.document == unit.document
                  and 0 < abs(other.sentence-unit.sentence) <= 2]
        for start, end in _spans(unit.tokens):
            withheld = unit.tokens[start:end]
            visible = unit.tokens[:start] + unit.tokens[end:]
            masked = _render(unit.tokens[:start] + (_GAP,) + unit.tokens[end:])
            offer(Pair(masked, unit.text), LessonEvidence(unit.source, unit.sentence, "gap", withheld))
            offer(Pair(_render(visible), unit.text), LessonEvidence(unit.source, unit.sentence, "drop", withheld))
            # Context-supported lessons must actually withhold information from
            # the current turn rather than leave another occurrence visible.
            if set(_fold(withheld)) & set(_fold(visible)):
                continue
            for support in nearby:
                if _contains(support.tokens, withheld):
                    offer(Pair(masked, unit.text, (support.text, "")),
                          LessonEvidence(unit.source, unit.sentence, "context_gap", withheld,
                                         support.source, support.sentence))
        order = list(unit.tokens)
        positions = [index for index, token in enumerate(order) if _word(token)]
        original = [order[index] for index in positions]
        shuffled = list(original)
        rng.shuffle(shuffled)
        if shuffled == original and len(set(original)) > 1:
            shuffled = original[1:] + original[:1]
        if shuffled != original:
            for index, token in zip(positions, shuffled):
                order[index] = token
            offer(Pair(_render(tuple(order)), unit.text), LessonEvidence(unit.source, unit.sentence, "reorder"))

    for bucket in buckets.values():
        rng.shuffle(bucket)
    pairs, provenance, seen = [], [], set()
    while len(pairs) < budget and any(buckets.values()):
        for operation in _OPERATIONS:
            if not buckets[operation] or len(pairs) >= budget:
                continue
            pair, evidence = buckets[operation].pop()
            key = pair.user, pair.assistant, pair.history
            if key not in seen:
                seen.add(key)
                pairs.append(pair)
                provenance.append(evidence)
    return Curriculum(tuple(pairs), tuple(provenance), sum(counts.values()))
