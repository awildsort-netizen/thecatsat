"""Sparse pairwise preference learning over contextual lexical interactions.

The learner receives teaching outcomes, not intent categories. Lexical joint
features can learn that a discriminating input token predicts an output token
across different surrounding frames. No whole-response neighbour score is a
decision feature: a global coefficient cannot reliably express such mappings.
"""
from collections import Counter
import math
import random
from dataclasses import asdict

from .text import words, sentences, tokenize, lexemes
from . import induce


def _terms(text):
    tokens = words(text.replace("’", "'"))
    result = set(lexemes(text)) | {a + " " + b for a, b in zip(tokens, tokens[1:])}
    surface = tokenize(text.replace("’", "'"))
    if surface:
        result |= {"start:" + surface[0], "end:" + surface[-1]}
    return result


def idf(texts):
    counts = Counter(t for text in texts for t in _terms(text))
    return {t: math.log(1 + len(texts) / (1 + count)) for t, count in counts.items()}


def similarity(left, right, weights):
    a, b = _terms(left), _terms(right)
    common = sum(weights.get(t, 1) ** 2 for t in sorted(a & b))
    norm = math.sqrt(sum(weights.get(t, 1)**2 for t in sorted(a)) * sum(weights.get(t, 1)**2 for t in sorted(b)))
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


def _output_terms(text):
    terms = _terms(text)
    tokens = words(text.replace("’", "'"))
    if tokens:
        terms |= {"^" + tokens[0], tokens[-1] + "$"}
    return terms


def _joint_features(prompt, history, text):
    """Normalized sparse current/history × output lexical compatibility."""
    output = sorted(_output_terms(text))[:64]
    result = {}
    for role, source in (("current", prompt), ("history_user", history[-2] if len(history) >= 2 else ""),
                         ("history_assistant", history[-1] if history else "")):
        inputs = sorted(_terms(source))[:64]
        scale = 1 / math.sqrt(max(1, len(inputs) * len(output)))
        for left in inputs:
            for right in output:
                result[role + "/" + left + "\x1f" + right] = scale
    return result


def _coverage(pairs, prompt, source, weights):
    """Available lexical material, not a truth or answerability classifier."""
    query = set(lexemes(prompt))
    material = {term for pair in pairs for term in lexemes(pair.assistant)} | set(lexemes(source))
    unseen = math.log1p(max(1, len(pairs)))
    total = sum(weights.get(term, unseen) for term in sorted(query))
    return sum(weights.get(term, unseen) for term in sorted(query & material)) / max(1e-8, total)


def _source_support(text, source, weights, unseen):
    requested, provided = set(lexemes(text)), set(lexemes(source))
    total = sum(weights.get(term, unseen) for term in sorted(requested))
    return sum(weights.get(term, unseen) for term in sorted(requested & provided))/max(1e-8, total)


def _likelihood(language, text, prompt="", history=(), source="", cache=None):
    key = text, prompt, tuple(history), source
    if cache is not None and key in cache:
        return cache[key]
    value = language.likelihood(text, prompt, history, source)
    if cache is not None and len(cache) < 8192:
        cache[key] = value
    return value


def _base_features(pairs, prompt, history, text, language=None, rules=(), source="", ledger=(), _cache=None):
    weights = idf([p.user for p in pairs])
    repeated = max((similarity(text, old, weights) for old in (ledger or history)[1::2][-3:]), default=0)
    licensed = float(any(tokenize(text.replace("’", "'")) == tokenize(realization.text.replace("’", "'"))
                         for realization in induce.apply(rules, prompt, history)))
    length = math.log1p(len(words(text))) / 4
    tokens = tokenize(text.replace("’", "'"))
    coverage = _coverage(pairs, prompt, source, weights)
    binding = induce.binding_evidence(rules, prompt, history, text)
    missing = max(1-coverage, binding["binding_gap"])
    overlap = similarity(prompt, text, weights)
    result = {"input_overlap": similarity(prompt, text, weights),
              "repeat": repeated, "length": length, "length_squared": length * length,
              "internal_repeat": 1-len(set(tokens))/max(1, len(tokens)),
              "echo": float(tokens == tokenize(prompt.replace("’", "'"))),
              "terminal": float(bool(tokens) and tokens[-1] in ".!?"),
              "induced_support": licensed, "knowledge_coverage": coverage,
              "missing_evidence": missing, "supported_overlap": coverage * overlap,
              # Directional evidence coverage does not make a useful source
              # farther away merely because it also contains extra material.
              "source_compatibility": _source_support(prompt, source, weights, math.log1p(max(1, len(pairs)))) *
                                      _source_support(text, source, weights, math.log1p(max(1, len(pairs)))) if source else 0.}
    result.update(binding)
    result.update(_joint_features(prompt, history, text))
    # Missing material can shape which words are appropriate, learned from
    # outcomes such as admissions of uncertainty. There is no output-only
    # prior: adding both coverage and missing-coverage lexical blocks would
    # algebraically recreate the context-independent attraction we avoid.
    output = sorted(_output_terms(text))[:64]
    scale = missing / math.sqrt(max(1, len(output)))
    if scale:
        result.update({"missing/" + term: scale for term in output})
        inputs = sorted(_terms(prompt))[:64]
        joint_scale = missing / math.sqrt(max(1, len(inputs)*len(output)))
        result.update({"missing_current/" + left + "\x1f" + right: joint_scale
                       for left in inputs for right in output})
    if language is not None:
        conditional = _likelihood(language, text, prompt, history, source, _cache)
        marginal = _likelihood(language, text, cache=_cache)
        result.update({"conditional": conditional / 8, "information_gain": (conditional-marginal) / 8})
        # Whole-response averages can hide an unrelated appended unit. Local
        # conditional evidence exposes that weak part; outcomes learn whether
        # the minimum, mean or spread is useful. Multi-sentence assembly remains
        # an available composition, and no unit receives a fixed topic penalty.
        units = sentences(text)[:8]
        if units:
            conditioned = [_likelihood(language, unit, prompt, history, source, _cache) for unit in units]
            gains = [value-_likelihood(language, unit, cache=_cache) for unit, value in zip(units, conditioned)]
            result.update({"unit_min_conditional": min(conditioned)/8,
                           "unit_mean_conditional": sum(conditioned)/(8*len(conditioned)),
                           "unit_min_gain": min(gains)/8,
                           "unit_conditional_spread": (max(conditioned)-min(conditioned))/8})
    return result


class Measurements(dict):
    """Numeric reply evidence plus bounded local units for learned aggregation."""
    def __init__(self, values, units=()):
        super().__init__(values)
        self.units = tuple(units)


def features(pairs, prompt, history, text, language=None, rules=(), source="", ledger=(), _cache=None):
    values = _base_features(pairs, prompt, history, text, language, rules, source, ledger, _cache)
    units = [(unit, _base_features(pairs, prompt, history, unit, language, rules, source, ledger, _cache))
             for unit in sentences(text)[:8]]
    return Measurements(values, units)


def _unit_scores(weights, measurements):
    return [(text, sum(weights.get("unit/" + key, 0)*value for key, value in features.items()))
            for text, features in getattr(measurements, "units", ())]


def _aggregate(weights, measurements):
    result = dict(measurements)
    scores = [value for _, value in _unit_scores(weights, measurements)]
    if scores:
        peak = max(scores)
        result.update({"unit_compatibility_spread": peak-min(scores),
                       "unit_compatibility_weakness": sum(scores)/len(scores)-min(scores),
                       "unit_compatibility_shortfall": sum(peak-value for value in scores)/math.sqrt(len(scores))})
    return result


def _fit_units(pairs, language, rules, cache, *, seed, audit=None):
    """Learn unit compatibility from the very same demonstrated outcomes.

    Every sentence in a demonstrated reply is positive in that situation.
    Other situations supply bounded hard/random negatives. The classifier has
    no output-only lexical prior and no knowledge of named topic categories.
    """
    units = sorted({unit for pair in pairs for unit in sentences(pair.assistant)[:8]})
    weights_idf = idf(units)
    valid = {}
    for pair in pairs:
        key = pair.user, tuple(pair.history)
        valid.setdefault(key, set()).update(tuple(tokenize(unit)) for unit in sentences(pair.assistant)[:8])
    rows, rng = [], random.Random(seed)
    for index, pair in enumerate(pairs):
        observed = pair.user if tokenize(pair.user) == tokenize(pair.assistant) else ""
        positives = list(dict.fromkeys(sentences(pair.assistant)[:8]))
        negatives = [unit for unit in units if tuple(tokenize(unit)) not in valid[(pair.user, tuple(pair.history))]]
        for text in positives:
            rows.append((_base_features(pairs, pair.user, pair.history, text, language, rules, observed, _cache=cache), 1))
        near = sorted(negatives, key=lambda text: -max(similarity(positive, text, weights_idf) for positive in positives))[:4] if positives else []
        picked = tuple(dict.fromkeys(near + rng.sample(negatives, min(4, len(negatives)))))
        for text in picked:
            rows.append((_base_features(pairs, pair.user, pair.history, text, language, rules, observed, _cache=cache), 0))
        if audit is not None:
            audit.append({"operation": "sentence-compatibility", "source_index": index,
                          "collection": "supplied rank-training sequence", "query": pair.user,
                          "candidate": pair.assistant, "supporting_history": list(pair.history),
                          "positive_units": positives, "negative_units": list(picked), "seed": seed})
    count = sum(label for _, label in rows)
    positives, negatives = max(1, count), max(1, len(rows)-count)
    vector = {}
    for epoch in range(50):
        rng.shuffle(rows)
        rate = .12/(1+epoch/20)
        for measurements, label in rows:
            dot = sum(vector.get(key, 0)*value for key, value in measurements.items())
            probability = 1/(1+math.exp(-max(-30, min(30, dot))))
            balance = len(rows)/(2*(positives if label else negatives))
            error = (label-probability)*balance
            for key, value in measurements.items():
                old = vector.get(key, 0)
                vector[key] = old + rate*(error*value-.003*old)
    return {"unit/" + key: value for key, value in vector.items()}


def fit(pairs, language=None, rules=(), *, seed=7, audit=None):
    if not pairs:
        return {}
    replies = sorted({text for p in pairs for text in [p.assistant] + sentences(p.assistant)})
    reply_idf = idf(replies)
    rng = random.Random(seed)
    likelihood_cache = {}
    unit_weights = _fit_units(pairs, language, rules, likelihood_cache, seed=seed+1, audit=audit)
    def measured(prompt, history, text, source=""):
        return _aggregate(unit_weights, features(pairs, prompt, history, text, language, rules, source, _cache=likelihood_cache))
    comparisons = []
    contexts = {}
    for pair in pairs:
        key = (tuple(tokenize(pair.user)), tuple(tuple(tokenize(turn)) for turn in pair.history))
        contexts.setdefault(key, set()).add(tuple(tokenize(pair.assistant)))
    for pair in pairs:
        key = (tuple(tokenize(pair.user)), tuple(tuple(tokenize(turn)) for turn in pair.history))
        valid = contexts[key]
        # Reconstruction demonstrations have an actual observed source: their
        # input text. Other lessons do not acquire fabricated supporting files.
        observed = pair.user if tokenize(pair.user) == tokenize(pair.assistant) else ""
        positive = measured(pair.user, pair.history, pair.assistant, observed)
        negatives = [text for text in replies if tuple(tokenize(text)) not in valid]
        # Nearby wrong replies expose binding and contextual errors that random,
        # unrelated negatives would make invisible to the learning objective.
        near = sorted(negatives, key=lambda text: -similarity(pair.assistant, text, reply_idf))[:4]
        splices = [pair.assistant + " " + text for text in rng.sample(negatives, min(2, len(negatives)))]
        incomplete = sentences(pair.assistant) if len(sentences(pair.assistant)) > 1 else []
        echoes = [pair.user] if tuple(tokenize(pair.user)) not in valid else []
        for text in near + rng.sample(negatives, min(4, len(negatives))) + splices + incomplete + echoes:
            if tuple(tokenize(text)) in valid:
                continue
            negative = measured(pair.user, pair.history, text, observed)
            difference = {k: positive.get(k, 0)-negative.get(k, 0) for k in sorted(positive.keys() | negative.keys())}
            comparisons.append({k: value for k, value in difference.items() if value})
        # General repetition examples use an unrelated current turn; the negative
        # was a valid earlier reply but has no claim to answering the new input.
        if negatives:
            previous = rng.choice(negatives)
            history = ("earlier turn", previous) + pair.history
            positive = measured(pair.user, history, pair.assistant, observed)
            negative = measured(pair.user, history, previous, observed)
            difference = {k: positive.get(k, 0)-negative.get(k, 0) for k in sorted(positive.keys() | negative.keys())}
            comparisons.append({k: value for k, value in difference.items() if value})
    from . import curriculum
    for situation in curriculum.binding_counterfactuals(pairs, rules):
        supported = measured(situation.query, situation.supporting_history, situation.candidate)
        unsupported = measured(situation.query, situation.counterfactual_history, situation.candidate)
        difference = {key: supported.get(key, 0)-unsupported.get(key, 0)
                      for key in sorted(supported.keys() | unsupported.keys())}
        comparisons.append({key: value for key, value in difference.items() if value})
        if audit is not None:
            record = asdict(situation)
            record["supporting_history"] = list(record["supporting_history"])
            record["counterfactual_history"] = list(record["counterfactual_history"])
            audit.append(record)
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
    return unit_weights | vector


def score(weights, measurements):
    return sum(weights.get(k, 0) * v for k, v in _aggregate(weights, measurements).items())


def describe(weights, measurements, *, limit=5):
    """Compact feature-group and strongest-contribution evidence for traces."""
    groups, contributions = {}, []
    for key, measurement in _aggregate(weights, measurements).items():
        value = weights.get(key, 0) * measurement
        group = key.split("/", 1)[0] if "/" in key else "relation"
        groups[group] = groups.get(group, 0) + value
        if value:
            contributions.append((abs(value), key, value))
    summary = ", ".join(f"{key}={value:+.3f}" for key, value in sorted(groups.items()))
    strongest = sorted(contributions, reverse=True)[:limit]
    def label(key):
        readable = key.replace(chr(31), "→")
        return readable if len(readable) <= 140 else readable[:137] + "..."
    detail = "; ".join(f"{label(key)}:{value:+.3f}" for _, key, value in strongest)
    local = sorted(_unit_scores(weights, measurements), key=lambda item: item[1])[:2]
    unit_detail = "; units " + ", ".join(f"{text[:32]!r}={value:+.2f}" for text, value in local) if local else ""
    return "learned preference [" + summary + "]" + ("; " + detail if detail else "") + unit_detail
