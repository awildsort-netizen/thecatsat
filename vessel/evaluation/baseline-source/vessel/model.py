"""A small conditional backoff language model, fitted entirely from files."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .corpus import Corpus, Document
from .text import tokenize, sentences, words


@dataclass(frozen=True)
class Pair:
    user: str
    assistant: str


@dataclass(frozen=True)
class Model:
    documents: tuple[Document, ...]
    pairs: tuple[Pair, ...]
    transitions: dict[tuple[str, ...], dict[str, float]]
    associations: dict[str, dict[str, float]]
    preferences: dict[str, float]
    roots: tuple[str, ...]

    def distribution(self, prefix, prompt=""):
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
        tokens = ["<s>"] + tokenize(text) + ["</s>"]
        scores = []
        for i in range(1, len(tokens)):
            counts = self.distribution(tokens[:i])
            scores.append(math.log((counts.get(tokens[i], 0) + .1) / (sum(counts.values()) + .1 * (len(counts) + 1))))
        return sum(scores) / max(1, len(scores))


def fit(corpus: Corpus) -> Model:
    documents, pairs = [], []
    for document in corpus.documents:
        if Path(document.path).suffix == ".jsonl":
            for number, line in enumerate(document.text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row["user"], str) or not isinstance(row["assistant"], str):
                        raise TypeError("user and assistant must be strings")
                    pairs.append(Pair(row["user"], row["assistant"]))
                    documents.append(Document(f"{document.path}:{number}", row["assistant"]))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{document.path}:{number}: invalid conversation: {exc}") from exc
        else:
            documents.append(document)
    transitions, associations = defaultdict(Counter), defaultdict(Counter)
    for document in documents:
        for sentence in sentences(document.text):
            tokens = ["<s>"] + tokenize(sentence) + ["</s>"]
            for i in range(1, len(tokens)):
                for length in range(min(2, i) + 1):
                    context = tuple(tokens[i-length:i]) if length else ()
                    transitions[context][tokens[i]] += 1
    for pair in pairs:
        for word in set(words(pair.user)):
            associations[word].update(words(pair.assistant))
    return Model(tuple(documents), tuple(pairs), {k: dict(v) for k, v in transitions.items()},
                 {k: dict(v) for k, v in associations.items()}, {}, corpus.roots)


def save(model, path):
    data = {"version": 1, "documents": [vars(d) for d in model.documents],
            "pairs": [vars(p) for p in model.pairs], "roots": model.roots,
            "transitions": [[list(k), v] for k, v in model.transitions.items()],
            "associations": model.associations, "preferences": model.preferences}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load(path):
    # JSON only: never unpickle executable model objects.
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unsupported model version")
    return Model(tuple(Document(**d) for d in data["documents"]), tuple(Pair(**p) for p in data["pairs"]),
                 {tuple(k): v for k, v in data["transitions"]}, data["associations"],
                 data["preferences"], tuple(data["roots"]))
