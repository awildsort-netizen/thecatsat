"""Lazy, root-bounded filesystem regions for situated composition.

World construction checks root metadata only. Listing one region exposes child
metadata, not child contents. A separately selected FileRegion can become a
DocumentView. Local metadata affinity is a compass, not a complete file index;
poorly named or presently distant material can remain undiscovered.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import fnmatch
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .compose import Evidence, Fit
from .corpus import Document
from .text import words
from . import recognize as byte_text


_SENSITIVE = re.compile(r"(^|[._-])(secret|secrets|credential|credentials|token|password|passwords|private|api_key|apikey|access_key|id_rsa|id_ed25519)([._-]|$)", re.I)


@dataclass(frozen=True)
class Policy:
    max_bytes: int = 262144
    max_entries: int = 64
    max_depth: int = 8
    exclude: tuple[str, ...] = ()
    max_pages: int = 4

    def __post_init__(self):
        if min(self.max_bytes, self.max_entries, self.max_depth, self.max_pages) <= 0:
            raise ValueError("World limits must be positive")


@dataclass(frozen=True)
class World:
    roots: tuple[str, ...]
    policy: Policy = Policy()

    def __post_init__(self):
        if not self.roots:
            raise ValueError("A world needs at least one configured root")
        roots = []
        for raw in self.roots:
            original = Path(raw).expanduser().absolute()
            if original.is_symlink():
                raise ValueError(f"Symlink world root: {original}")
            root = original.resolve(strict=True)
            if not root.is_dir():
                raise ValueError(f"World root is not a directory: {root}")
            roots.append(str(root))
        object.__setattr__(self, "roots", tuple(dict.fromkeys(roots)))


@dataclass(frozen=True)
class Compass:
    query: str = ""
    affinities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DirectoryRegion:
    root: str
    relative: str = ""
    trail: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    offset: int = 0
    page: int = 0


@dataclass(frozen=True)
class FileRegion:
    root: str
    relative: str
    size: int = 0
    trail: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class DirectoryListing:
    region: DirectoryRegion
    directories: tuple[DirectoryRegion, ...]
    files: tuple[FileRegion, ...]
    errors: tuple[str, ...] = ()
    truncated: bool = False


@dataclass(frozen=True)
class DocumentView:
    region: FileRegion
    document: Document | None
    trail: tuple[str, ...]
    errors: tuple[str, ...] = ()
    bytes_read: int = 0
    recognition: byte_text.Recognition | None = None


def _allowed(policy, relative, *, file=False):
    path = PurePosixPath(relative)
    if any(part.startswith(".") or _SENSITIVE.search(part) for part in path.parts):
        return False
    if any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in policy.exclude):
        return False
    return True


def _location(world, root, relative):
    if root not in world.roots:
        raise ValueError("Region root is outside the configured world")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Region crosses a root boundary")
    if len(path.parts) > world.policy.max_depth:
        raise ValueError("Region exceeds the depth horizon")
    if not _allowed(world.policy, relative):
        raise ValueError("Region is excluded by policy")
    return root, path.parts


def _directory_fd(world, root, relative):
    root, parts = _location(world, root, relative)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(root, flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _affinity(region, compass):
    path = region.relative or Path(region.root).name
    names = set(words(str(PurePosixPath(path).with_suffix("")).replace("_", " ").replace("-", " ")))
    query = set(words(compass.query))
    overlap = len(names & query) / max(1, len(query))
    learned = sum(compass.affinities.get(term, 0.) for term in names)
    cost = .01 * len(PurePosixPath(region.relative).parts)
    return 2 * overlap + learned - cost, (
        f"metadata-overlap:{overlap:.4f}", f"learned-affinity:{learned:.4f}", f"depth-cost:{cost:.4f}")


def enter(world: World) -> tuple[DirectoryRegion, ...]:
    """Offer configured roots; proximity belongs to prospective interactions."""
    return tuple(DirectoryRegion(root, trail=(f"root:{root}",), evidence=("configured-root",))
                 for root in world.roots)


def browse(region: DirectoryRegion, world: World) -> DirectoryListing:
    """Observe at most one directory page; never recursively scan or read text."""
    directories, files, errors, truncated = [], [], [], False
    visited = replace(region, trail=region.trail + (f"visit:{region.relative or '.'}",
                                                   f"page:{region.page}@{region.offset}"))
    descriptor = None
    try:
        if (type(region.offset) is not int or type(region.page) is not int or region.page < 0
                or region.page >= world.policy.max_pages or region.offset != region.page * world.policy.max_entries):
            raise ValueError("Directory metadata page is outside the page horizon")
        descriptor = _directory_fd(world, region.root, region.relative)
        with os.scandir(descriptor) as entries:
            for index, entry in enumerate(entries):
                if index < region.offset:
                    continue
                if index >= region.offset + world.policy.max_entries:
                    truncated = True
                    break
                relative = str(PurePosixPath(region.relative) / entry.name)
                if not _allowed(world.policy, relative) or entry.is_symlink():
                    continue
                if len(PurePosixPath(relative).parts) > world.policy.max_depth:
                    continue
                try:
                    metadata = entry.stat(follow_symlinks=False)
                    trail = visited.trail + (f"discovered:{relative}",)
                    if stat.S_ISDIR(metadata.st_mode):
                        directories.append(DirectoryRegion(region.root, relative, trail))
                    elif stat.S_ISREG(metadata.st_mode) and _allowed(world.policy, relative, file=True):
                        files.append(FileRegion(region.root, relative, metadata.st_size, trail))
                except OSError as exc:
                    errors.append(f"metadata:{relative}:{type(exc).__name__}")
    except (OSError, ValueError) as exc:
        errors.append(f"directory:{region.relative or '.'}:{type(exc).__name__}:{exc}")
    finally:
        if descriptor is not None:
            os.close(descriptor)
    # Preserve the observed region's identity. Growing a projected region's
    # trail on every observation would manufacture progress from bookkeeping
    # and repeatedly re-open an unchanged directory. Child trails retain visits.
    return DirectoryListing(region, tuple(sorted(directories, key=lambda r: r.relative)),
                            tuple(sorted(files, key=lambda r: r.relative)), tuple(errors), truncated)


def child_directory(listing: DirectoryListing) -> tuple[DirectoryRegion, ...]:
    """Expose observed directory objects without choosing a route."""
    return listing.directories


def child_file(listing: DirectoryListing) -> tuple[FileRegion, ...]:
    """Expose observed file metadata; content reads remain a separate action."""
    return listing.files


def next_page(listing: DirectoryListing, world: World) -> DirectoryRegion:
    """Offer one further bounded observation when this page was truncated."""
    region = listing.region
    _location(world, region.root, region.relative)
    if not listing.truncated:
        raise ValueError("No further metadata page is available")
    if region.page + 1 >= world.policy.max_pages:
        raise ValueError("The metadata page horizon is reached")
    offset = region.offset + world.policy.max_entries
    return replace(region, offset=offset, page=region.page+1,
                   trail=region.trail + (f"page-step:{region.page+1}@{offset}",))


def recognizer() -> byte_text.TextRecognizer:
    return byte_text.fit(byte_text.teaching_examples())


def document(file: FileRegion, world: World, recognizer: byte_text.TextRecognizer | None = None) -> DocumentView:
    """Read exactly one selected, permitted file with anchored no-symlink opens."""
    trail = file.trail + (f"read:{file.relative}",)
    data = b""
    parent = None
    recognition = None
    try:
        _, parts = _location(world, file.root, file.relative)
        if not parts or not _allowed(world.policy, file.relative, file=True):
            raise ValueError("File is excluded by policy")
        parent = _directory_fd(world, file.root, str(PurePosixPath(*parts[:-1])))
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(parts[-1], flags, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("Selected object is not a regular file")
            if metadata.st_size > world.policy.max_bytes:
                raise ValueError("File exceeds the byte horizon")
            data = stream.read(min(4096, world.policy.max_bytes + 1))
            learned = recognizer if recognizer is not None else byte_text.fit(byte_text.teaching_examples())
            recognition = byte_text.recognize(data, learned)
            if not recognition.is_text:
                raise ValueError("Binary or unsupported text prefix")
            data += stream.read(world.policy.max_bytes + 1 - len(data))
        if len(data) > world.policy.max_bytes:
            raise ValueError("File exceeds the byte horizon")
        text = data.decode(recognition.encoding)
        if any(ord(character) < 32 and character not in "\n\r\t" for character in text):
            raise ValueError("Binary control characters")
        return DocumentView(file, Document(file.relative, text, material=text), trail, bytes_read=len(data), recognition=recognition)
    except (OSError, UnicodeError, ValueError) as exc:
        return DocumentView(file, None, trail, (f"file:{file.relative}:{type(exc).__name__}:{exc}",), len(data), recognition)
    finally:
        if parent is not None:
            os.close(parent)


def region_fit(fit: Fit) -> Evidence:
    if not isinstance(fit.value, (DirectoryRegion, FileRegion)):
        return Evidence(0, "not a filesystem region")
    compass = fit.context.find(Compass)
    if not isinstance(compass, Compass):
        return Evidence(0, "no situated compass")
    score, components = _affinity(fit.value, compass)
    return Evidence(score, "world region " + ", ".join(components))
