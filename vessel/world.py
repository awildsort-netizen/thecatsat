"""Lazy world construction: regions revealed by interaction, never a full map.

Directories are regions; files are habitats; a read file becomes a document
whose sentences are local material. Access stays inside configured roots.
Hidden, sensitive-looking, oversized, binary and symlinked things are quietly
elsewhere — a capability that cannot act here returns None.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .jsonread import Parse
from .lang import Material, Tokens, _content, _overlap, _words, split_sentences

_SENSITIVE = re.compile(
    r"(^|[._-])(secret|secrets|credential|credentials|token|password|"
    r"passwords|private|key|keys|id_rsa|id_ed25519|env)([._-]|$)", re.I)

max_file_bytes = 65536
max_region_entries = 24
max_region_depth = 6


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


def read_file(ref: FileRef, world: World) -> Document | None:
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
    return Document(text, ref.name)


def _datalike(doc: Document) -> bool:
    return doc.origin.endswith(".json") or doc.text.lstrip()[:1] in ("{", "[")


def glean(doc: Document, tokens: Tokens) -> Material | None:
    """Sentences of this document that face the current prompt. Prose only:
    data-shaped text is the reading journey's ground, not sentence ground."""
    if _datalike(doc):
        return None
    asked = _content(tokens.words)
    scored = sorted(
        ((_overlap(asked, _content(_words(s))), i, s)
         for i, s in enumerate(split_sentences(doc.text))),
        key=lambda item: (-item[0], item[1]))
    kept = tuple(s for match, _, s in scored[:4] if match > 0)
    return Material(kept, doc.origin) if kept else None


def start_json(doc: Document) -> Parse | None:
    """A document shaped like data affords a reading journey. The Parse
    product widens the neighborhood to the reader's own capabilities."""
    if _datalike(doc):
        return Parse(doc.text, 0, (), None, doc.origin)
    return None
