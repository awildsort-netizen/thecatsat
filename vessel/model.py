"""A small conditional backoff language model, fitted entirely from files."""
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from .corpus import Corpus, Document
from .text import tokenize, sentences, words
from . import language as token_model, rank, induce
from . import memory as episode_memory
from . import formatlearn


@dataclass(frozen=True)
class Pair:
    user: str
    assistant: str
    history: tuple[str, ...] = ()


@dataclass(frozen=True)
class Model:
    documents: tuple[Document, ...]
    pairs: tuple[Pair, ...]
    transitions: dict[tuple[str, ...], dict[str, float]]
    associations: dict[str, dict[str, float]]
    preferences: dict[str, float]
    roots: tuple[str, ...]
    language: token_model.Language | None = field(default=None, repr=False)
    ranking: dict[str, float] = field(default_factory=dict, repr=False)
    rules: tuple = field(default=(), repr=False)
    rehearsals: tuple[Pair, ...] = field(default=(), repr=False)
    rehearsal_sources: tuple[dict, ...] = field(default=(), repr=False)
    ranking_schema: int = 2
    memory: episode_memory.Policy | None = field(default=None, repr=False)
    ranking_sources: tuple[dict, ...] = field(default=(), repr=False)
    grammar: formatlearn.Grammar | None = field(default=None, repr=False)
    grammar_sources: tuple[dict, ...] = field(default=(), repr=False)

    def distribution(self, prefix, prompt="", history=()):
        if self.language is not None:
            return self.language.distribution(prefix, prompt, history)
        counts = {}
        for length in (2, 1, 0):
            key = tuple(prefix[-length:]) if length else ()
            if key in self.transitions:
                counts = self.transitions[key]
                break
        topic = Counter()
        for word in set(words(prompt)):
            topic.update(self.associations.get(word, {}))
        return {token: count * (1 + min(8, topic[token])) for token, count in counts.items()}

    def likelihood(self, text):
        if self.language is not None:
            return self.language.likelihood(text)
        tokens = ["<s>"] + tokenize(text) + ["</s>"]
        scores = []
        for i in range(1, len(tokens)):
            counts = self.distribution(tokens[:i])
            scores.append(math.log((counts.get(tokens[i], 0) + .1) / (sum(counts.values()) + .1 * (len(counts) + 1))))
        return sum(scores) / max(1, len(scores))


def fit(corpus: Corpus) -> Model:
    from .compose import Composer, Missing
    from . import learning
    try:
        return Composer(learning, max_depth=8, max_calls=64).solve(Model, {"corpus": corpus}, stop=lambda _: True)
    except Missing as exc:
        raise ValueError("Could not learn a model from this corpus: " + str(exc)) from exc


def save(model, path):
    data = {"version": 4, "ranking_schema": model.ranking_schema, "documents": [vars(d) for d in model.documents],
            "pairs": [vars(p) for p in model.pairs], "roots": model.roots,
            "transitions": [[list(k), v] for k, v in model.transitions.items()],
            "associations": model.associations, "preferences": model.preferences,
            "language": token_model.encode(model.language), "ranking": model.ranking,
            "rules": induce.encode(model.rules), "rehearsals": [vars(p) for p in model.rehearsals],
            "rehearsal_sources": list(model.rehearsal_sources), "memory": episode_memory.encode(model.memory),
            "ranking_sources": list(model.ranking_sources), "grammar": formatlearn.encode(model.grammar),
            "grammar_sources": list(model.grammar_sources)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load(path):
    # JSON only: never unpickle executable model objects.
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["version"] not in (1, 2, 3, 4):
        raise ValueError("Unsupported model version")
    return Model(tuple(Document(**d) for d in data["documents"]),
                 tuple(Pair(p["user"], p["assistant"], tuple(p.get("history", ()))) for p in data["pairs"]),
                 {tuple(k): v for k, v in data["transitions"]}, data["associations"],
                 data["preferences"], tuple(data["roots"]), token_model.decode(data.get("language")),
                 data.get("ranking", {}), induce.decode(data.get("rules", [])),
                 tuple(Pair(p["user"], p["assistant"], tuple(p.get("history", ()))) for p in data.get("rehearsals", [])),
                 tuple(data.get("rehearsal_sources", [])), data.get("ranking_schema", 1), episode_memory.decode(data.get("memory")),
                 tuple(data.get("ranking_sources", [])), formatlearn.decode(data.get("grammar")),
                 tuple(data.get("grammar_sources", [])))
