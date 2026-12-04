"""Infer conventions for a bounded family of typed, delimited serializations.

Native examples reveal primitive/sequence/mapping structure. Generic copy,
affix, join and recursive-child combinators are supplied. Their textual
conventions are inferred without JSON punctuation, spellings or parser imports.
This is restricted format learning, not arbitrary grammar discovery.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


class FormatError(ValueError):
    pass


class AmbiguousFormat(FormatError):
    pass


@dataclass(frozen=True)
class FormatExample:
    source: str
    value: object


@dataclass(frozen=True)
class Affix:
    prefix: str
    suffix: str


@dataclass(frozen=True)
class Sequence:
    prefix: str
    separator: str
    suffix: str


@dataclass(frozen=True)
class Mapping:
    prefix: str
    separator: str
    key_separator: str
    suffix: str


@dataclass(frozen=True)
class Literal:
    source: str
    value: object


@dataclass(frozen=True)
class Support:
    production: str
    examples: tuple[int, ...]


@dataclass(frozen=True)
class Grammar:
    string: Affix
    integer: Affix
    sequence: Sequence
    mapping: Mapping
    literals: tuple[Literal, ...]
    evidence: tuple[Support, ...]

    def describe(self):
        return asdict(self)


def _safe(value):
    return isinstance(value, str) and len(value) <= 64 and all(character.isalnum() or character in " _-" for character in value)


def _kind(value):
    if value is None or isinstance(value, bool):
        return "literal"
    if isinstance(value, str):
        if not _safe(value):
            raise FormatError("Only unescaped alphanumeric/space/underscore/hyphen strings are supported")
        return "string"
    if isinstance(value, int):
        if len(str(value)) > 32:
            raise FormatError("Integer demonstration exceeds 32 decimal digits")
        return "integer"
    if isinstance(value, (list, dict)):
        if len(value) > 4:
            raise FormatError("Teaching containers support at most four children")
        return "sequence" if isinstance(value, list) else "mapping"
    raise FormatError("Unsupported native demonstration type")


def _unique(candidates, role):
    if not candidates:
        raise FormatError("Inconsistent " + role + " evidence")
    if len(candidates) != 1:
        raise AmbiguousFormat(f"{role} has {len(candidates)} supported conventions")
    return next(iter(candidates))


def _affixes(rows, role):
    if len({example.value for _, example in rows}) < 2:
        raise AmbiguousFormat(role + " convention needs two distinct values")
    possible = None
    for _, example in rows:
        payload = example.value if role == "string" else str(example.value)
        candidates = set()
        for index in range(len(example.source)-len(payload)+1):
            if example.source.startswith(payload, index):
                prefix, suffix = example.source[:index], example.source[index+len(payload):]
                if max(len(prefix), len(suffix)) <= 8:
                    candidates.add((prefix, suffix))
        possible = candidates if possible is None else possible & candidates
    prefix, suffix = _unique(possible or set(), role)
    if role == "string" and (not prefix or not suffix):
        raise AmbiguousFormat("String convention needs explicit observable boundaries")
    if role == "string" and any(suffix in example.value for _, example in rows):
        raise FormatError("An unescaped string contains its learned closing boundary")
    return Affix(prefix, suffix)


def _primitive(value, string, integer, literals):
    kind = _kind(value)
    if kind == "string":
        return string.prefix + value + string.suffix
    if kind == "integer":
        return integer.prefix + str(value) + integer.suffix
    if kind == "literal":
        return next(literal.source for literal in literals if type(literal.value) is type(value) and literal.value == value)
    raise FormatError("Only shallow containers are accepted as teaching evidence")


def _integer_image(source, convention):
    if not source.startswith(convention.prefix) or not source.endswith(convention.suffix):
        return False
    stop = len(source)-len(convention.suffix) if convention.suffix else len(source)
    payload = source[len(convention.prefix):stop]
    try:
        return 1 <= len(payload) <= 32 and str(int(payload)) == payload
    except ValueError:
        return False


def _align(source, pieces):
    """Bounded factorization around known child encodings, not a decoder."""
    found, visits = [], 0
    def visit(index, end, prefix, gaps):
        nonlocal visits
        visits += 1
        if visits > 512:
            raise AmbiguousFormat("Child alignment budget reached")
        if index == len(pieces):
            suffix = source[end:]
            if max(map(len, (prefix, suffix) + gaps), default=0) <= 8:
                found.append((prefix, gaps, suffix))
            return
        start = source.find(pieces[index], end)
        while start >= 0:
            visit(index+1, start+len(pieces[index]), source[:start] if index == 0 else prefix,
                  gaps + (source[end:start],) if index else ())
            start = source.find(pieces[index], start+1)
    visit(0, 0, "", ())
    return found


def _sequence(rows, render):
    multi = [example for _, example in rows if len(example.value) >= 2]
    if not multi:
        raise AmbiguousFormat("sequence separator has no multi-element evidence")
    if not any(not example.value for _, example in rows):
        raise AmbiguousFormat("sequence boundaries need an empty example")
    possible = None
    for example in multi:
        parts = [render(value) for value in example.value]
        candidates = {(prefix, gaps[0], suffix) for prefix, gaps, suffix in _align(example.source, parts)
                      if prefix and suffix and gaps[0] and len(set(gaps)) == 1}
        possible = candidates if possible is None else possible & candidates
    valid = {candidate for candidate in possible or () if all(
        candidate[0] + candidate[1].join(render(value) for value in example.value) + candidate[2] == example.source
        for _, example in rows)}
    return Sequence(*_unique(valid, "sequence delimiter/separator"))


def _mapping(rows, render):
    multi = [example for _, example in rows if len(example.value) >= 2]
    if not multi:
        raise AmbiguousFormat("mapping separator has no multi-member evidence")
    if not any(not example.value for _, example in rows):
        raise AmbiguousFormat("mapping boundaries need an empty example")
    possible = None
    for example in multi:
        if not all(isinstance(key, str) for key in example.value):
            raise FormatError("Mapping keys must be strings")
        pieces = [render(part) for key, value in example.value.items() for part in (key, value)]
        candidates = {(prefix, gaps[1], gaps[0], suffix) for prefix, gaps, suffix in _align(example.source, pieces)
                      if prefix and suffix and gaps[0] and gaps[1]
                      and len(set(gaps[::2])) == len(set(gaps[1::2])) == 1}
        possible = candidates if possible is None else possible & candidates
    valid = {candidate for candidate in possible or () if all(
        candidate[0] + candidate[1].join(render(key) + candidate[2] + render(value)
                                        for key, value in example.value.items()) + candidate[3] == example.source
        for _, example in rows)}
    return Mapping(*_unique(valid, "mapping delimiter/separator"))


def fit(examples: tuple[FormatExample, ...]) -> Grammar:
    """Infer one convention consistent with all supplied shallow examples."""
    if not 1 <= len(examples) <= 64:
        raise FormatError("Supply between one and 64 examples")
    grouped = {kind: [] for kind in ("string", "integer", "literal", "sequence", "mapping")}
    for index, example in enumerate(examples):
        if not isinstance(example.source, str) or not 1 <= len(example.source) <= 512:
            raise FormatError("Teaching source must contain between one and 512 characters")
        grouped[_kind(example.value)].append((index, example))
    string, integer = _affixes(grouped["string"], "string"), _affixes(grouped["integer"], "integer")
    if integer.suffix and "0" <= integer.suffix[0] <= "9":
        raise FormatError("Digit-leading integer suffixes are outside this reader family")
    literals, evidence = [], []
    for value in (True, False, None):
        rows = [(index, example) for index, example in grouped["literal"] if example.value is value]
        if not rows:
            raise AmbiguousFormat("Missing primitive literal demonstration")
        source = _unique({example.source for _, example in rows}, "literal")
        literals.append(Literal(source, value))
        evidence.append(Support("literal:" + repr(value), tuple(index for index, _ in rows)))
    if len({literal.source for literal in literals}) != len(literals):
        raise AmbiguousFormat("Distinct native literals share a spelling")
    if any(_integer_image(literal.source, integer) for literal in literals):
        raise AmbiguousFormat("A primitive literal shares an integer encoding")
    render = lambda value: _primitive(value, string, integer, literals)
    sequence, mapping = _sequence(grouped["sequence"], render), _mapping(grouped["mapping"], render)
    if not integer.suffix and any("0" <= boundary[0] <= "9" for boundary in
                                  (sequence.separator, sequence.suffix, mapping.separator, mapping.suffix)):
        raise FormatError("Digit-leading integer-adjacent boundaries are outside this reader family")
    starts = (string.prefix, sequence.prefix, mapping.prefix)
    if any(a.startswith(b) or b.startswith(a) for index, a in enumerate(starts) for b in starts[index+1:]):
        raise AmbiguousFormat("Value boundaries have overlapping prefixes")
    if any(literal.source.startswith(prefix) for literal in literals for prefix in starts):
        raise AmbiguousFormat("A literal overlaps a structured-value prefix")
    spellings = tuple(literal.source for literal in literals)
    if any(a.startswith(b) or b.startswith(a) for index, a in enumerate(spellings) for b in spellings[index+1:]):
        raise AmbiguousFormat("Primitive literal spellings have ambiguous prefixes")
    for production in (sequence, mapping):
        if production.separator.startswith(production.suffix) or production.suffix.startswith(production.separator):
            raise AmbiguousFormat("A collection separator overlaps its closing boundary")
        if any(production.suffix.startswith(prefix) or prefix.startswith(production.suffix) for prefix in starts):
            raise AmbiguousFormat("A closing boundary overlaps a value prefix")
    evidence.extend(Support(kind, tuple(index for index, _ in grouped[kind]))
                    for kind in ("string", "integer", "sequence", "mapping"))
    return Grammar(string, integer, sequence, mapping, tuple(literals), tuple(evidence))


def explore(source: str, grammar: Grammar, *, max_chars: int = 2048, max_calls: int | None = None):
    """Request native output through discovered, format-neutral capabilities."""
    from .compose import Composer
    from . import formatflow
    if not isinstance(source, str) or not 1 <= max_chars <= 8192 or len(source) > max_chars:
        raise FormatError("Format source character limit exceeded")
    if max_calls is not None and not 1 <= max_calls <= 100000:
        raise FormatError("Format call budget must be between one and 100000")
    engine = Composer(formatflow, width=1, horizon=16, max_depth=4*len(source)+16,
                      max_calls=max_calls if max_calls is not None else min(100000, 80*len(source)+128))
    return engine.explore(formatflow.Native, {"state": formatflow.State(source), "grammar": grammar}, stop=lambda _: True)


def read(source: str, grammar: Grammar, *, max_chars: int = 2048, max_calls: int | None = None) -> object:
    from .compose import Missing, Ambiguous
    try:
        return explore(source, grammar, max_chars=max_chars, max_calls=max_calls).choose().value.value
    except (Missing, Ambiguous) as exc:
        raise FormatError("No supported reading within learned conventions and bounds: " + str(exc)) from exc


def encode(grammar: Grammar | None):
    """Return plain snapshot data; no executable productions are serialized."""
    if grammar is None:
        return None
    return {"version": 1, "string": asdict(grammar.string), "integer": asdict(grammar.integer),
            "sequence": asdict(grammar.sequence), "mapping": asdict(grammar.mapping),
            "literals": [asdict(literal) for literal in grammar.literals],
            "evidence": [{"production": support.production, "examples": list(support.examples)}
                         for support in grammar.evidence]}


def decode(data) -> Grammar | None:
    """Restore bounded learned convention data, with no parser/eval imports."""
    if data is None:
        return None
    try:
        if not isinstance(data, dict) or data["version"] != 1:
            raise FormatError("Unsupported learned grammar snapshot")
        def boundary(value, *, empty=True):
            if not isinstance(value, str) or len(value) > 8 or (not empty and not value):
                raise FormatError("Invalid learned boundary")
            return value
        string = Affix(boundary(data["string"]["prefix"], empty=False), boundary(data["string"]["suffix"], empty=False))
        integer = Affix(boundary(data["integer"]["prefix"]), boundary(data["integer"]["suffix"]))
        sequence = Sequence(*(boundary(data["sequence"][key], empty=False) for key in ("prefix", "separator", "suffix")))
        mapping = Mapping(*(boundary(data["mapping"][key], empty=False) for key in ("prefix", "separator", "key_separator", "suffix")))
        rows = data["literals"]
        if not isinstance(rows, list) or len(rows) != 3:
            raise FormatError("A grammar needs three distinct native literal demonstrations")
        literals = []
        for row in rows:
            value, source = row["value"], row["source"]
            if (value is not None and type(value) is not bool) or not isinstance(source, str) or not 1 <= len(source) <= 512:
                raise FormatError("Invalid learned literal")
            literals.append(Literal(source, value))
        if {type(item.value).__name__ + repr(item.value) for item in literals} != {"boolTrue", "boolFalse", "NoneTypeNone"}:
            raise FormatError("Missing or duplicated native literal")
        if len({item.source for item in literals}) != 3:
            raise AmbiguousFormat("Distinct literals share a spelling")
        starts = (string.prefix, sequence.prefix, mapping.prefix)
        if any(a.startswith(b) or b.startswith(a) for index, a in enumerate(starts) for b in starts[index+1:]):
            raise AmbiguousFormat("Value boundaries have overlapping prefixes")
        if any(item.source.startswith(prefix) for item in literals for prefix in starts):
            raise AmbiguousFormat("A literal overlaps a value prefix")
        if any(_integer_image(item.source, integer) for item in literals):
            raise AmbiguousFormat("A literal shares an integer encoding")
        spellings = tuple(item.source for item in literals)
        if any(a.startswith(b) or b.startswith(a) for index, a in enumerate(spellings) for b in spellings[index+1:]):
            raise AmbiguousFormat("Primitive spellings have ambiguous prefixes")
        if integer.suffix and "0" <= integer.suffix[0] <= "9":
            raise FormatError("Digit-leading integer suffix")
        if not integer.suffix and any("0" <= boundary[0] <= "9" for boundary in
                                     (sequence.separator, sequence.suffix, mapping.separator, mapping.suffix)):
            raise FormatError("Digit-leading integer-adjacent boundary")
        for production in (sequence, mapping):
            if production.separator.startswith(production.suffix) or production.suffix.startswith(production.separator):
                raise AmbiguousFormat("A separator overlaps its closing boundary")
            if any(production.suffix.startswith(prefix) or prefix.startswith(production.suffix) for prefix in starts):
                raise AmbiguousFormat("A closing boundary overlaps a value prefix")
        supports = data["evidence"]
        if not isinstance(supports, list) or len(supports) != 7:
            raise FormatError("Invalid learned support records")
        evidence = []
        for row in supports:
            indices = row["examples"]
            if not isinstance(indices, list) or not indices or any(type(index) is not int or not 0 <= index < 64 for index in indices):
                raise FormatError("Invalid supporting example index")
            evidence.append(Support(row["production"], tuple(indices)))
        if {row.production for row in evidence} != {"string", "integer", "sequence", "mapping", "literal:True", "literal:False", "literal:None"}:
            raise FormatError("Unknown or missing learned production support")
        return Grammar(string, integer, sequence, mapping, tuple(literals), tuple(evidence))
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, FormatError):
            raise
        raise FormatError("Invalid learned grammar snapshot: " + str(exc)) from exc
