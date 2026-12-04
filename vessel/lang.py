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


def extend_draft(draft: Draft, model: Model) -> Draft | None:
    """One more step along the learned transitions; the composer re-enters
    this capability as each longer draft arrives on the heap."""
    if len(draft.words) >= max_draft_words or draft.words[-1:] == (".",):
        return None
    key = " ".join(draft.words[-2:])
    nexts = model.transitions.get(key)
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
    """Answer with the nearest supporting sentence from gathered material."""
    asked = _content(tokens.words)
    scored = sorted(
        ((_overlap(asked, _content(_words(s))), i, s)
         for i, s in enumerate(material.sentences)),
        key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] <= 0:
        return None
    best = scored[0][2]
    if not best.rstrip().endswith((".", "!", "?")):
        best = best.rstrip() + "."
    return Reply(best[:1].upper() + best[1:], material.origin)
