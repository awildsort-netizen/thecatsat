"""Small language capabilities: the raw material of conversational flow.

Each function is an ordinary annotated callable the composer can discover.
None means "not applicable in this situation", never an error. Randomness is
seeded from the model and the draft, so journeys are reproducible yet not
identical across prompts.
"""
from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass

from .model import Model

_TOKEN = re.compile(r"[a-z0-9]+|[.!?]")
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")

max_draft_words = 28
min_reply_words = 4


@dataclass(frozen=True)
class Prompt:
    text: str


@dataclass(frozen=True)
class Tokens:
    words: tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class Material:
    sentences: tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class Draft:
    words: tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class Reply:
    text: str
    origin: str


@dataclass(frozen=True)
class Unfaced:
    """On the heap only after no facing reply could be reached. Its presence
    lets gathered language speak; until then exploration is not crowded out
    by an unrelated continuation."""


def _words(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(text.lower()))


def split_sentences(text: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in _SENTENCE.findall(text) if s.strip())


def _content(words) -> frozenset[str]:
    return frozenset(w for w in words if w not in ".!?" and len(w) > 2)


def _overlap(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def render(words: tuple[str, ...]) -> str:
    out = ""
    for word in words:
        if word in ".!?":
            out = out.rstrip() + word + " "
        else:
            out += word + " "
    text = out.strip()
    text = re.sub(r"\bi\b", "I", text)
    return text[:1].upper() + text[1:] if text else text


def tokenize(prompt: Prompt) -> Tokens:
    return Tokens(_words(prompt.text), "prompt")


def note_sentences(model: Model, text: str, *, live: bool = False) -> int:
    """Count sentence starts and bigram transitions. Live notes stay in the
    gathered tables, which are the language opened during this conversation."""
    starts = model.gathered if live else model.starts
    transitions = (model.gathered_transitions if live else model.transitions)
    noted = 0
    for sentence in split_sentences(text):
        words = list(_words(sentence))
        if words and words[-1] not in ".!?":
            words.append(".")
        if len(words) < 3:
            continue
        start = " ".join(words[:2])
        starts[start] = starts.get(start, 0) + 1
        for i in range(len(words) - 2):
            key = " ".join(words[i:i + 2])
            bucket = transitions.setdefault(key, {})
            bucket[words[i + 2]] = bucket.get(words[i + 2], 0) + 1
        noted += 1
    return noted


def recall(tokens: Tokens, model: Model) -> Material | None:
    """Taught exchanges whose situation resembles this one."""
    asked = _content(tokens.words)
    scored = []
    for user, assistant in model.lessons:
        match = _overlap(asked, _content(_words(user)))
        if match > 0:
            scored.append((match, user, assistant))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    sentences = []
    for _, _, assistant in scored[:3]:
        sentences.extend(split_sentences(assistant))
    return Material(tuple(sentences[:5]), "lessons")


def note_exchange(model: Model, user: str, assistant: str) -> None:
    """An utterance and its reply are one sequence, so a later prompt can
    continue from words it just used, through the reply."""
    left = [w for w in _words(user) if w not in ".!?"]
    right = list(_words(assistant))
    if not left or not right:
        return
    if right[-1] not in ".!?":
        right.append(".")
    seq = left + right
    for i in range(len(seq) - 2):
        key = " ".join(seq[i:i + 2])
        bucket = model.transitions.setdefault(key, {})
        nxt = seq[i + 2]
        bucket[nxt] = bucket.get(nxt, 0) + 1


def prefix_draft(tokens: Tokens, model: Model) -> Draft | None:
    """The prompt is a prefix. Where its last two words already lead
    somewhere, continue from there instead of choosing a fresh start."""
    words = tuple(w for w in tokens.words if w not in ".!?")
    if len(words) < 2:
        return None
    tail = words[-2:]
    key = " ".join(tail)
    if key in model.transitions:
        origin = "model"
        nxt = model.transitions[key]
    elif key in model.gathered_transitions:
        origin = "live"
        nxt = model.gathered_transitions[key]
    else:
        return None
    if set(nxt) <= {".", "!", "?"}:
        return None
    return Draft(tail, origin)


def seed_draft(tokens: Tokens, model: Model) -> Draft | None:
    """Open a continuation only where learned affinity points somewhere."""
    asked = _content(tokens.words)
    best, best_score = None, 0.0
    for start, count in sorted(model.starts.items()):
        first_two = frozenset(start.split())
        pull = sum(model.affinity.get(t, {}).get(w, 0)
                   for t in asked for w in first_two)
        if pull <= 0:
            continue
        score = pull * (1 + count)
        if score > best_score:
            best, best_score = start, score
    if best is None:
        return None
    return Draft(tuple(best.split()), "model")


def seed_live(tokens: Tokens, model: Model, unfaced: Unfaced) -> Draft | None:
    """Continue from files opened on this journey, and only once the search
    has shown that nothing already faces the prompt. The prior's transitions
    are not used."""
    del tokens, unfaced
    if not model.gathered:
        return None
    start = max(model.gathered, key=lambda s: (model.gathered[s], s))
    return Draft(tuple(start.split()), "live")


def extend_draft(draft: Draft, model: Model) -> Draft | None:
    """One more step along the learned transitions; the composer re-enters
    this capability as each longer draft arrives on the heap."""
    if len(draft.words) >= max_draft_words or draft.words[-1:] == (".",):
        return None
    key = " ".join(draft.words[-2:])
    table = (model.gathered_transitions if draft.origin == "live"
             else model.transitions)
    nexts = table.get(key)
    if not nexts:
        return None
    ordered = sorted(nexts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    rng = random.Random(model.seed + zlib.crc32(" ".join(draft.words).encode()))
    choice = rng.choices([w for w, _ in ordered],
                         weights=[c for _, c in ordered])[0]
    return Draft(draft.words + (choice,), draft.origin)


def finish_draft(draft: Draft) -> Reply | None:
    if draft.words[-1:] in ((".",), ("!",), ("?",)):
        if len(draft.words) > min_reply_words:
            return Reply(render(draft.words), draft.origin)
        return None
    if len(draft.words) >= max_draft_words - 4:
        return Reply(render(draft.words + (".",)), draft.origin)
    return None


def quote_reply(material: Material, tokens: Tokens) -> Reply | None:
    """Answer with the nearest supporting sentence. A word that appears in
    one sentence outranks a word that is repeated through the material,
    when both cover the prompt equally."""
    asked = _content(tokens.words)
    parsed = [(_content(_words(sentence)), index, sentence)
              for index, sentence in enumerate(material.sentences)]
    seen: dict[str, int] = {}
    for words, _, _ in parsed:
        for word in words:
            seen[word] = seen.get(word, 0) + 1
    scored = []
    for words, index, sentence in parsed:
        shared = asked & words
        if not shared or not words:
            continue
        cover = len(shared) / min(len(asked), len(words))
        rare = sum(1.0 / seen[word] for word in shared) / len(shared)
        scored.append((cover, rare, -index, sentence))
    if not scored:
        return None
    scored.sort(reverse=True)
    best = scored[0][3]
    if not best.rstrip().endswith((".", "!", "?")):
        best = best.rstrip() + "."
    return Reply(best[:1].upper() + best[1:], material.origin)
