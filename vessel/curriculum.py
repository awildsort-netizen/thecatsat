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
from difflib import SequenceMatcher
from pathlib import PurePosixPath
import random
import re

from .corpus import Document
from .model import Pair
from .text import sentences
from .text import tokenize
from .text import words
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


@dataclass(frozen=True)
class SourceCounterfactual:
    query: str
    candidate: str
    alternative: str
    source: str
    alternative_source: str
    history: tuple[str, ...]
    substitutions: tuple[tuple[str, str], ...]
    operation: str
    source_index: int
    displaced_index: int | None = None
    collection: str = "supplied rank-training sequence"
    alternative_substitutions: tuple[tuple[str, str], ...] = ()
    extra_index: int | None = None
    source_joiner: str = ""


@dataclass(frozen=True)
class NativeComparison:
    query: str
    candidate: str
    alternative: str
    source: str
    alternative_source: str
    path: tuple[str, ...]
    operation: str
    source_index: int
    history: tuple[str, ...] = ()
    extra_index: int | None = None
    collection: str = "supplied format-teaching sequence"
    extra_collection: str = "supplied rank-training sequence"
    alternative_path: tuple[str, ...] = ()
    appended_base: str = ""


def native_projections(formats, pairs=(), *, seed=7, budget=128):
    """Rank executable path lookup/rendering outcomes from given native data.

    This observes no target files and supplies no format grammar or questions.
    The source/native demonstrations license their own member lookups; keys or
    indices are the query. Whole observations, different members and appended
    existing outcomes provide counterfactual renderings of the same material.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Counterfactual budget must be between zero and 512")
    pairs, rng, result = tuple(pairs), random.Random(seed), []
    for index, example in enumerate(tuple(formats)[:64]):
        pending, regions = [((), example.value)], []
        while pending and len(regions) < 64:
            path, value = pending.pop(0)
            if path:
                regions.append((path, value))
            if len(path) >= 6:
                continue
            children = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
            pending.extend((path+(str(key),), child) for key, child in list(children)[:64])
        for path, value in regions:
            if len(result) >= budget:
                return tuple(result[:budget])
            candidate = ".".join(path)+": "+str(value)
            common = dict(query=" ".join(path), candidate=candidate, source=example.source,
                          alternative_source=example.source, path=path, source_index=index)
            for alternative in dict.fromkeys((example.source, str(example.value))):
                if alternative != candidate:
                    result.append(NativeComparison(alternative=alternative, operation="native-projection-whole", **common))
            other = next(((other_path, other_value) for other_path, other_value in regions if other_path != path), None)
            if other is not None:
                other_path, other_value = other
                result.append(NativeComparison(alternative=".".join(other_path)+": "+str(other_value),
                                               operation="native-projection-other", alternative_path=other_path, **common))
            if pairs:
                extra = rng.randrange(len(pairs))
                for label, base in (("candidate", candidate), ("source", example.source)):
                    result.append(NativeComparison(alternative=base+" "+pairs[extra].assistant,
                                                   operation="native-projection-appended", extra_index=extra,
                                                   appended_base=label, **common))
    return tuple(result[:budget])


def source_counterfactuals(pairs, *, seed=7, budget=128):
    """Teach lexical binding to hypothetical observations of supplied material.

    These rank-only exercises preserve an existing query/outcome relation while
    consistently replacing rare shared words and one outcome-only word with
    fresh symbols. They do not add facts or words to the language corpus. The
    literal transformed outcome is the source: membership, substitution and
    removal provide executable supervision without a conversational dispatcher.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Counterfactual budget must be between zero and 512")
    pairs = tuple(pairs)
    vocabulary = {word for pair in pairs for word in words(pair.user+" "+pair.assistant+" "+" ".join(pair.history))}
    frequency = {}
    for pair in pairs:
        for word in set(words(pair.user+" "+pair.assistant)):
            frequency[word] = frequency.get(word, 0)+1
    rng, used, result = random.Random(seed), set(vocabulary), []
    def fresh():
        while True:
            word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(9))
            if word not in used:
                used.add(word)
                return word
    def replace(text, substitutions):
        return _TOKEN.sub(lambda match: substitutions.get(match.group().casefold(), match.group()), text)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    for index in indices:
        if len(result) >= budget:
            break
        pair = pairs[index]
        inputs, outputs = set(words(pair.user)), set(words(pair.assistant))
        shared = sorted(inputs & outputs, key=lambda word: (frequency[word], word))[:2]
        values = sorted(outputs-inputs, key=lambda word: (frequency[word], word))[:1]
        if not shared or not values:
            continue
        substitutions = {word: fresh() for word in shared+values}
        query, candidate = replace(pair.user, substitutions), replace(pair.assistant, substitutions)
        history = tuple(replace(turn, substitutions) for turn in pair.history)
        common = dict(query=query, candidate=candidate, source=candidate, history=history,
                      substitutions=tuple(substitutions.items()), source_index=index)
        result.append(SourceCounterfactual(alternative=pair.assistant, alternative_source=candidate,
                                          operation="source-renamed", **common))
        changed = dict(substitutions)
        changed[values[0]] = fresh()
        result.append(SourceCounterfactual(alternative=replace(pair.assistant, changed), alternative_source=candidate,
                                          alternative_substitutions=tuple(changed.items()), operation="source-value-changed", **common))
        result.append(SourceCounterfactual(alternative=candidate, alternative_source="",
                                          alternative_substitutions=tuple(substitutions.items()), operation="source-removed", **common))
        other = next((other for other in indices if other != index and
                      not set(words(candidate)) <= set(words(pairs[other].assistant))), None)
        if other is not None:
            result.append(SourceCounterfactual(alternative=candidate, alternative_source=pairs[other].assistant,
                                              alternative_substitutions=tuple(substitutions.items()),
                                              operation="source-displaced", displaced_index=other, **common))
            expanded = candidate+"\n"+pairs[other].assistant
            result.append(SourceCounterfactual(alternative=expanded, alternative_source=expanded,
                                              operation="source-expanded", extra_index=other, source_joiner="\n",
                                              **(common | {"source": expanded})))
    return tuple(result[:budget])


def source_distractors(pairs, *, seed=7, budget=128):
    """A wrong reply remains wrong when its own literal source is observed.

    Reuse taught outcomes and their contexts unchanged. One lexical near miss
    and one sampled alternative per situation expose source/relevance
    confounding without inventing a reply or labeling a file route desirable.
    Equivalent outcomes taught in the same situation are excluded.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Counterfactual budget must be between zero and 512")
    pairs, rng, result = tuple(pairs), random.Random(seed), []
    valid = {}
    for pair in pairs:
        valid.setdefault((tuple(tokenize(pair.user)), tuple(pair.history)), set()).add(tuple(tokenize(pair.assistant)))
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    for index in indices:
        if len(result) >= budget:
            break
        pair = pairs[index]
        permitted = valid[(tuple(tokenize(pair.user)), tuple(pair.history))]
        others = [other for other in indices if tuple(tokenize(pairs[other].assistant)) not in permitted]
        if not others:
            continue
        query = set(words(pair.user))
        near = max(others, key=lambda other: len(query & set(words(pairs[other].assistant)))/max(1, len(set(words(pairs[other].assistant)))))
        for other in dict.fromkeys((near, rng.choice(others))):
            observed = pair.user if tokenize(pair.user) == tokenize(pair.assistant) else ""
            alternative = pairs[other].assistant
            result.append(SourceCounterfactual(query=pair.user, candidate=pair.assistant, alternative=alternative,
                source=observed, alternative_source=alternative, history=tuple(pair.history), substitutions=(),
                operation="source-irrelevant", source_index=index, displaced_index=other))
    return tuple(result[:budget])


def source_rebindings(pairs, *, budget=128):
    """An observed relation can supply an answer absent from earlier outcomes.

    A one-word substitution between two existing input frames licenses a
    counterfactual observation of the first outcome under the second name.
    The replacement must be familiar from inputs/history but absent from all
    outcomes. Its earlier response is the negative only in the newly observed
    situation; no label identifies uncertainty or a conversational intent.
    """
    if not 0 <= budget <= 512:
        raise ValueError("Counterfactual budget must be between zero and 512")
    pairs, result = tuple(pairs), []
    material = {word for pair in pairs for word in words(pair.assistant)}
    lexicon = {word for pair in pairs for text in (pair.user,)+tuple(pair.history) for word in words(text)}
    input_only = lexicon-material
    for index, pair in enumerate(pairs):
        original = words(pair.user)
        output = set(words(pair.assistant))
        for other_index, other in enumerate(pairs):
            if len(result) >= budget:
                return tuple(result)
            if index == other_index or pair.history != other.history:
                continue
            replacement = words(other.user)
            changes = [change for change in SequenceMatcher(None, original, replacement, autojunk=False).get_opcodes()
                       if change[0] != "equal"]
            if len(changes) != 1:
                continue
            tag, first, last, start, end = changes[0]
            if tag != "replace" or last-first != 1 or end-start != 1:
                continue
            old, new = original[first], replacement[start]
            if old not in output or new not in input_only:
                continue
            mapping = {old: new}
            replace = lambda text: _TOKEN.sub(lambda match: mapping.get(match.group().casefold(), match.group()), text)
            query, candidate = replace(pair.user), replace(pair.assistant)
            if tokenize(query) != tokenize(other.user) or tokenize(candidate) == tokenize(other.assistant):
                continue
            result.append(SourceCounterfactual(query=query, candidate=candidate, alternative=other.assistant,
                source=candidate, alternative_source=candidate, history=tuple(pair.history), substitutions=((old, new),),
                operation="source-rebound", source_index=index, displaced_index=other_index))
    return tuple(result)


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
