"""Conservative sequence transductions induced from paired demonstrations.

No dialogue intents or response templates are supplied by the application.
Two examples propose a generalization; every matching example must validate it.
This learner handles correlated contiguous substitutions, not arbitrary meaning.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
import re


_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", re.UNICODE)
_MARK = "\x00"
_MAX_SLOT = 24


def _tokens(text):
    return tuple(_TOKEN.findall(text))


def _fold(tokens):
    return tuple(t.casefold().replace("’", "'") for t in tokens)


def _utterance(text):
    tokens = _tokens(text)
    # Terminal prose punctuation is orthography, not a semantic slot. Keep
    # internal punctuation and output punctuation; normalize the input boundary.
    while tokens and tokens[-1] in ".!?":
        tokens = tokens[:-1]
    return tokens


def _source(prompt, history, history_size):
    if history_size:
        if len(history) < history_size:
            return None
        result = []
        for index, text in enumerate(history[-history_size:]):
            result.extend((_MARK + str(index), *_utterance(text)))
        return tuple(result) + (_MARK + "q",) + _utterance(prompt)
    return _utterance(prompt)


def _render(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    return re.sub(r"([(\[{])\s+", r"\1", text)


def _transform(tokens, operation):
    if operation == "copy":
        return tokens
    if operation == "lower":
        return tuple(t.lower() for t in tokens)
    if operation == "upper":
        return tuple(t.upper() for t in tokens)
    if operation == "capitalize":
        return (tokens[0][:1].upper() + tokens[0][1:],) + tokens[1:]
    if operation == "title":
        return tuple(t[:1].upper() + t[1:] for t in tokens)
    raise ValueError("Unknown learned string transformation")


@dataclass(frozen=True)
class Slot:
    index: int


@dataclass(frozen=True)
class Emission:
    index: int
    operations: tuple[str, ...] = ("copy",)


@dataclass(frozen=True)
class Rule:
    source: tuple[str | Slot, ...]
    target: tuple[str | Emission, ...]
    support: tuple[int, ...]
    history_size: int = 0

    def describe(self):
        def part(item):
            if isinstance(item, Slot):
                return "{" + str(item.index) + "}"
            if isinstance(item, Emission):
                return "{" + str(item.index) + ":" + "/".join(item.operations) + "}"
            return item.replace(_MARK, "history:")
        return " ".join(map(part, self.source)) + " -> " + " ".join(map(part, self.target))


@dataclass(frozen=True)
class Realization:
    text: str
    support: int
    bindings: dict[str, str]
    rule: str


def _matches(pattern, source):
    """At most two parses are needed: a second distinct parse is ambiguous."""
    if max(len(pattern), len(source)) > 256:
        return []
    normalized = _fold(source)
    results = []

    def visit(pi, si, bindings):
        if len(results) >= 2:
            return
        if pi == len(pattern):
            if si == len(source):
                results.append(dict(bindings))
            return
        part = pattern[pi]
        if isinstance(part, str):
            if si < len(source) and normalized[si] == part:
                visit(pi + 1, si + 1, bindings)
            return
        if part.index in bindings:
            prior = bindings[part.index]
            if _fold(source[si:si+len(prior)]) == _fold(prior):
                visit(pi + 1, si + len(prior), bindings)
            return
        remaining = len(pattern) - pi - 1
        for length in range(1, min(_MAX_SLOT, len(source) - si - remaining) + 1):
            value = source[si:si+length]
            if any(token.startswith(_MARK) for token in value):
                break
            bindings[part.index] = value
            visit(pi + 1, si + length, bindings)
        bindings.pop(part.index, None)

    visit(0, 0, {})
    return results


def _output(rule, bindings):
    result = []
    for part in rule.target:
        if isinstance(part, str):
            result.append(part)
            continue
        alternatives = {_transform(bindings[part.index], operation) for operation in part.operations}
        # Equally supported operations must agree on this input. We do not guess
        # how an unseen multiword name should be cased from singleword lessons.
        if len(alternatives) != 1:
            return None
        result.extend(alternatives.pop())
    return tuple(result)


def _propose(left, right, history_size):
    a = _source(left.user, tuple(getattr(left, "history", ())), history_size)
    b = _source(right.user, tuple(getattr(right, "history", ())), history_size)
    if a is None or b is None or max(len(a), len(b)) > 256:
        return None
    pattern, substitutions = [], []
    for operation, i, j, k, l in SequenceMatcher(None, _fold(a), _fold(b), autojunk=False).get_opcodes():
        if operation == "equal":
            pattern.extend(_fold(a[i:j]))
        else:
            first, second = a[i:j], b[k:l]
            if not first or not second or max(len(first), len(second)) > _MAX_SLOT:
                return None
            if any(t.startswith(_MARK) for t in first + second):
                return None
            signature = (_fold(first), _fold(second))
            prior = next((index for index, (sa, sb) in enumerate(substitutions)
                          if (_fold(sa), _fold(sb)) == signature), None)
            if prior is None:
                prior = len(substitutions)
                substitutions.append((first, second))
            # Correlated repeated spans are one variable. Matching subsequently
            # enforces equality rather than guessing which source to copy.
            pattern.append(Slot(prior))
    # Unanchored substitution of one entire utterance for another is an example
    # lookup, not evidence of a transferable transduction.
    anchors = [t for t in pattern if isinstance(t, str) and not t.startswith(_MARK)]
    if not substitutions or len(anchors) < 2 or len(substitutions) > 4:
        return None
    oa, ob = _tokens(left.assistant), _tokens(right.assistant)
    if max(len(oa), len(ob)) > 256:
        return None
    target, used = [], set()
    for operation, i, j, k, l in SequenceMatcher(None, _fold(oa), _fold(ob), autojunk=False).get_opcodes():
        if operation == "equal":
            if oa[i:j] != ob[k:l]:
                return None
            target.extend(oa[i:j])
            continue
        first, second = oa[i:j], ob[k:l]
        options = []
        for index, (sa, sb) in enumerate(substitutions):
            operations = tuple(op for op in ("copy", "lower", "upper", "capitalize", "title")
                               if _transform(sa, op) == first and _transform(sb, op) == second)
            if operations:
                # Copying preserves spelling and case and has lower complexity
                # than a case operation. It is the most specific explanation.
                options.append(Emission(index, ("copy",) if "copy" in operations else operations))
        if len(options) != 1:
            return None
        target.append(options[0])
        used.add(options[0].index)
    if not used:
        return None
    return Rule(tuple(pattern), tuple(target), (), history_size)


def fit(pairs) -> tuple[Rule, ...]:
    """Infer bounded, validated rules from duck-typed user/assistant examples."""
    pairs = tuple(pairs)
    if len(pairs) > 200:
        raise ValueError("Sequence induction supports at most 200 teaching pairs")
    candidates = {}
    for (i, left), (j, right) in combinations(enumerate(pairs), 2):
        lh, rh = tuple(getattr(left, "history", ())), tuple(getattr(right, "history", ()))
        sizes = (0,) if not lh and not rh else ((min(2, len(lh)),) if lh and rh and min(2, len(lh)) == min(2, len(rh)) else ())
        for size in sizes:
            rule = _propose(left, right, size)
            if rule is not None:
                candidates[(rule.source, rule.target, rule.history_size)] = rule
    result = []
    for rule in candidates.values():
        supporters = []
        valid = True
        for index, pair in enumerate(pairs):
            source = _source(pair.user, tuple(getattr(pair, "history", ())), rule.history_size)
            if source is None:
                continue
            matches = _matches(rule.source, source)
            if not matches:
                continue
            if len(matches) != 1 or _output(rule, matches[0]) != _tokens(pair.assistant):
                valid = False
                break
            supporters.append(index)
        if valid and len(supporters) >= 2:
            result.append(Rule(rule.source, rule.target, tuple(supporters), rule.history_size))
    result.sort(key=lambda rule: (-len(rule.support), -sum(isinstance(t, str) for t in rule.source), rule.describe()))
    return tuple(result[:128])


def apply(rules, prompt: str, history=()) -> tuple[Realization, ...]:
    """Return only unambiguous realizations licensed by a learned sequence rule."""
    result, seen = [], set()
    for rule in rules:
        source = _source(prompt, tuple(history), rule.history_size)
        if source is None:
            continue
        matches = _matches(rule.source, source)
        if len(matches) != 1:
            continue
        output = _output(rule, matches[0])
        if output is None:
            continue
        text = _render(output)
        if text in seen:
            continue
        seen.add(text)
        result.append(Realization(text, len(rule.support), {str(k): _render(v) for k, v in matches[0].items()}, rule.describe()))
    return tuple(result)


def binding_evidence(rules, prompt: str, history, text: str) -> dict[str, float]:
    """Measure learned output constraints against the available situation.

    These are features for a learner, not gates or a response selector. A
    history-dependent rule supplies both a query shape and a correlated output
    shape. An output with that shape may still have an unavailable or wrong
    binding. No conversational intent names are encoded in this operation.
    """
    rules = tuple(rules)
    contextual = tuple(rule for rule in rules if rule.history_size)
    required, claim = False, False
    for rule in contextual:
        marker = next((i for i, part in enumerate(rule.source) if part == _MARK + "q"), None)
        if marker is not None and _matches(rule.source[marker+1:], _utterance(prompt)):
            required = True
        target = tuple(part.casefold().replace("’", "'") if isinstance(part, str) else Slot(part.index)
                       for part in rule.target)
        if _matches(target, _tokens(text)):
            claim = True
    # The same output form may also be licensed by a current-only rule. A
    # missing history argument on one route does not invalidate another valid
    # derivation of the claim from the current input.
    realized = apply(rules, prompt, history)
    licensed = any(_fold(_tokens(item.text)) == _fold(_tokens(text)) for item in realized)
    return {"binding_required": float(required), "binding_available": float(bool(realized)),
            "binding_claim": float(claim), "binding_licensed": float(licensed),
            "binding_unlicensed": float(claim and not licensed),
            "binding_gap": float(required and not realized)}


def encode(rules) -> list[dict]:
    """Plain JSON-compatible rule representation; never executable code."""
    return [{"source": [part if isinstance(part, str) else {"slot": part.index} for part in rule.source],
             "target": [part if isinstance(part, str) else {"slot": part.index, "operations": list(part.operations)}
                        for part in rule.target],
             "support": list(rule.support), "history_size": rule.history_size} for rule in rules]


def decode(rows) -> tuple[Rule, ...]:
    """Load the bounded data representation emitted by encode."""
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError("Invalid induced rule list")
    result = []
    for row in rows:
        source, target = [], []
        for part in row["source"]:
            source.append(part if isinstance(part, str) else Slot(int(part["slot"])))
        for part in row["target"]:
            if isinstance(part, str):
                target.append(part)
            else:
                operations = tuple(part["operations"])
                if not operations or any(op not in {"copy", "lower", "upper", "capitalize", "title"} for op in operations):
                    raise ValueError("Invalid induced string operation")
                target.append(Emission(int(part["slot"]), operations))
        indices = {part.index for part in source if isinstance(part, Slot)}
        if not indices or min(indices) < 0 or max(indices) > 3 or any(part.index not in indices for part in target if isinstance(part, Emission)):
            raise ValueError("Invalid induced variable references")
        size = int(row.get("history_size", 0))
        if size not in (0, 1, 2) or max(len(source), len(target)) > 256:
            raise ValueError("Invalid induced context or pattern size")
        support = tuple(int(i) for i in row["support"])
        if len(set(support)) < 2 or min(support) < 0:
            raise ValueError("An induced rule needs two supporting demonstrations")
        result.append(Rule(tuple(source), tuple(target), support, size))
    return tuple(result)
