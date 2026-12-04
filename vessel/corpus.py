"""Explicit-root, bounded UTF-8 discovery. Never import or execute corpus code."""
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class Document:
    path: str
    text: str
    material: str = ""
    offset: int = 0


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    skipped: tuple[str, ...]
    roots: tuple[str, ...]


def read(roots, *, max_bytes=262144, max_total=4194304, max_files=256, exclude=()):
    if not roots:
        raise ValueError("At least one explicit corpus root is required")
    if min(max_bytes, max_total, max_files) <= 0:
        raise ValueError("Corpus limits must be positive")
    documents, skipped, configured, seen = [], [], [], set()
    total = 0
    sensitive = re.compile(r"(^|[._-])(secret|secrets|credential|credentials|token|password|passwords|private|api_key|apikey|access_key|id_rsa|id_ed25519)([._-]|$)", re.I)
    suffixes = {".txt", ".md", ".rst", ".jsonl", ".py", ".csv", ".ts", ".js"}
    def allowed(path):
        return not (path.name.startswith(".") or sensitive.search(path.name) or
                    any(fnmatch.fnmatch(str(path), pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in exclude))
    for raw in roots:
        original = Path(raw).expanduser().absolute()
        # Resolve only after rejecting a symlink root; symlink descendants are
        # rejected as well. Every opened file is checked against this boundary.
        if original.is_symlink():
            raise ValueError(f"Symlink corpus roots are not allowed: {original}")
        root = original.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"Corpus root must be a directory: {root}")
        configured.append(str(root))
        for folder, directories, files in os.walk(root, followlinks=False, onerror=lambda e: skipped.append(str(e))):
            directories[:] = sorted(d for d in directories if allowed(Path(folder)/d) and not (Path(folder)/d).is_symlink())
            for name in sorted(files):
                path = Path(folder) / name
                if not allowed(path) or path.suffix.lower() not in suffixes:
                    skipped.append(f"excluded: {path}")
                    continue
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    skipped.append(f"outside boundary or symlink: {path}")
                    continue
                if path in seen:
                    continue
                seen.add(path)
                if len(documents) >= max_files:
                    skipped.append("file limit reached")
                    return Corpus(tuple(documents), tuple(skipped), tuple(configured))
                try:
                    # O_NOFOLLOW also closes the final-component symlink race.
                    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    with os.fdopen(fd, "rb") as stream:
                        data = stream.read(max_bytes + 1)
                    if len(data) > max_bytes:
                        skipped.append(f"size limit: {path}")
                        continue
                    if total + len(data) > max_total:
                        skipped.append("total byte limit reached")
                        return Corpus(tuple(documents), tuple(skipped), tuple(configured))
                    if b"\0" in data:
                        skipped.append(f"binary: {path}")
                        continue
                    text = data.decode("utf-8")
                    if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
                        skipped.append(f"binary controls: {path}")
                        continue
                    documents.append(Document(str(path.relative_to(root)), text))
                    total += len(data)
                except (OSError, UnicodeError) as exc:
                    skipped.append(f"unreadable: {path}: {type(exc).__name__}")
    return Corpus(tuple(documents), tuple(skipped), tuple(configured))
