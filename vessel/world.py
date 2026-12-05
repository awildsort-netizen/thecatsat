"""Lazy world construction: regions revealed by interaction, never a full map.

Directories are regions; files are habitats; a read file becomes a document
whose sentences are local material. Access stays inside configured roots.
Hidden, sensitive-looking, oversized, binary and symlinked things are quietly
elsewhere — a capability that cannot act here returns None.
"""
from __future__ import annotations

import ast
import io
import logging
import os
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

from .json.read import Parse
from .lang import (Material, Tokens, _content, _overlap, _words,
                   note_sentences, split_sentences)
from .model import Model

_SENSITIVE = re.compile(
    r"(^|[._-])(secret|secrets|credential|credentials|token|password|"
    r"passwords|private|key|keys|id_rsa|id_ed25519|env)([._-]|$)", re.I)

max_file_bytes = 65536
max_region_entries = 24
max_region_depth = 6

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class World:
    """Configured roots; the only gate between the heap and the filesystem."""
    roots: tuple[str, ...]

    @classmethod
    def at(cls, *roots: str | Path) -> "World":
        resolved = []
        for raw in roots:
            path = Path(raw).expanduser().resolve()
            if path.is_dir():
                resolved.append(str(path))
        return cls(tuple(dict.fromkeys(resolved)))

    def admits(self, path: Path) -> bool:
        try:
            real = path.resolve()
        except OSError:
            return False
        return any(str(real) == root or str(real).startswith(root + os.sep)
                   for root in self.roots)


@dataclass(frozen=True)
class Region:
    path: str
    name: str
    depth: int


@dataclass(frozen=True)
class FileRef:
    path: str
    name: str


@dataclass(frozen=True)
class Document:
    text: str
    origin: str
    facing: tuple[str, ...] = ()


def gates(world: World) -> tuple[Region, ...]:
    """Where exploration can begin."""
    return tuple(Region(root, Path(root).name, 0) for root in world.roots)


def survey_region(region: Region, world: World) -> tuple[Region | FileRef, ...] | None:
    """Open one region and reveal its local neighborhood, nothing more."""
    base = Path(region.path)
    if region.depth >= max_region_depth or not world.admits(base):
        return None
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return None
    revealed: list[Region | FileRef] = []
    for entry in entries[:max_region_entries * 2]:
        if len(revealed) >= max_region_entries:
            break
        name = entry.name
        if name.startswith(".") or _SENSITIVE.search(name) or entry.is_symlink():
            continue
        if entry.is_dir():
            revealed.append(Region(str(entry), name, region.depth + 1))
        elif entry.is_file():
            revealed.append(FileRef(str(entry), name))
    return tuple(revealed) or None


def read_file(ref: FileRef, world: World, tokens: Tokens) -> Document | None:
    path = Path(ref.path)
    if not world.admits(path) or _SENSITIVE.search(path.name):
        return None
    try:
        if path.is_symlink() or path.stat().st_size > max_file_bytes:
            return None
        text = path.read_bytes().decode("utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    if not text.strip():
        return None
    return Document(text, ref.name, tokens.words)


def _datalike(doc: Document) -> bool:
    return doc.origin.endswith(".json") or doc.text.lstrip()[:1] in ("{", "[")


def _faces(words: tuple[str, ...], text: str) -> bool:
    asked = frozenset(w for w in words if w not in ".!?")
    if not asked:
        return False
    return bool(asked & frozenset(_words(text)))


def _speakable(doc: Document) -> str | None:
    """Prose, or the comments and docstrings of source. Data stays with the
    reader; braces are not sentence material."""
    if _datalike(doc):
        return None
    sentences = _source_sentences(doc)
    if sentences is None:
        text = doc.text.strip()
        return text or None
    if not sentences:
        return None
    return " ".join(sentences)


def _source_sentences(doc: Document) -> tuple[str, ...] | None:
    try:
        tree = ast.parse(doc.text, filename=doc.origin)
    except (SyntaxError, ValueError):
        return None

    passages: list[tuple[int, int, str]] = []
    previous_line = -1
    previous_column = -1
    previous_standalone = False
    try:
        for token in tokenize.generate_tokens(io.StringIO(doc.text).readline):
            if token.type != tokenize.COMMENT:
                continue
            text = token.string[1:].strip()
            line, column = token.start
            standalone = not token.line[:column].strip()
            if (text and passages and standalone and previous_standalone
                    and line == previous_line + 1 and column == previous_column):
                start_line, start_column, previous = passages[-1]
                passages[-1] = (start_line, start_column, previous + " " + text)
            elif text:
                passages.append((line, column, text))
            previous_line = line
            previous_column = column
            previous_standalone = standalone and bool(text)
    except (tokenize.TokenError, IndentationError) as error:
        _log.warning("Cannot tokenize source %s: %s", doc.origin, error)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            text = ast.get_docstring(node)
            if text:
                first = node.body[0]
                passages.append((first.lineno, first.col_offset, text))
    if not passages and not any(isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                   ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
                   ast.AugAssign)) for node in tree.body):
        return None
    passages.sort(key=lambda passage: (passage[0], passage[1]))
    return tuple(sentence for _, _, text in passages
                 for sentence in split_sentences(text))


def glean(doc: Document, tokens: Tokens) -> Material | None:
    """Prompt-facing prose or source comments, without executing the source."""
    if _datalike(doc):
        return None
    asked = _content(tokens.words)
    sentences = _source_sentences(doc)
    if sentences is None:
        sentences = split_sentences(doc.text)
    scored = sorted(
        ((_overlap(asked, _content(_words(s))), i, s)
         for i, s in enumerate(sentences)),
        key=lambda item: (-item[0], item[1]))
    kept = tuple(s for match, _, s in scored[:4] if match > 0)
    return Material(kept, doc.origin) if kept else None


def start_json(doc: Document) -> Parse | None:
    """A document shaped like data affords a reading journey. The Parse
    product widens the neighborhood to the reader's own capabilities.
    A document opened against a prompt is entered only when that prompt
    faces the text; a document with no facing words is itself the request."""
    if not _datalike(doc):
        return None
    if doc.facing and not _faces(doc.facing, doc.text):
        return None
    return Parse(doc.text, 0, (), None, doc.origin)


def absorb(doc: Document, model: Model) -> Model | None:
    """Fold one opened document into a successor model. The prior stays
    intact; the conversation's live model is this successor."""
    if doc.origin in model.noticed:
        return None
    text = _speakable(doc)
    if text is None:
        return None
    nxt = model.branch()
    if note_sentences(nxt, text, live=True) == 0:
        return None
    nxt.noticed = tuple(model.noticed) + (doc.origin,)
    return nxt
