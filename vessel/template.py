"""Templates whose holes are filled from the heap.

A `@train` test is a lesson the composer can read. String assertions in that
test are cut against the names assigned in the same test: where an assigned
value sits inside the assertion, or where an f-string already names a hole,
the assertion becomes a template. `fill` writes one ink into the hole of the
same name and returns the next template; the composer re-enters it until
`render` (or `speak`) finds no holes left. Two names for one value stay
as `{left|right}` until an ink chooses one.

The assertion is the specimen. Later ink can fill the same template.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .world import Document

_HOLE = re.compile(
    r"\{([A-Za-z_][A-Za-z0-9_]*(?:\|[A-Za-z_][A-Za-z0-9_]*)*)\}")


def train(fn):
    """Mark a test as a lesson. The mark is read from source, not from a registry."""
    fn.__dict__["trained_lesson"] = True
    return fn


@dataclass(frozen=True)
class Template:
    text: str


@dataclass(frozen=True)
class Ink:
    """A named string. `{name}` in a template takes the ink of that name."""
    name: str
    text: str


@dataclass(frozen=True)
class Lesson:
    """One assertion, cut into a template, with the inks the test itself bound."""
    template: Template
    inks: tuple[Ink, ...]


@dataclass(frozen=True)
class Speech:
    text: str


@dataclass(frozen=True)
class String:
    """Rendered text. A distinct request from a bare str, so the goal stays
    in this module."""
    text: str


def lessons(source: str) -> tuple[Lesson, ...] | None:
    """Cut `@train` tests in this source. None when the source has no lesson."""
    if "@train" not in source:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    found: list[Lesson] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _marked(node):
            found.extend(_from_function(node))
    return tuple(found) or None


def marked_form(source: str) -> str:
    """Structure of the marked tests only. Whitespace is not part of the form."""
    if "@train" not in source:
        return ""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    body = [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and _marked(node)]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            body.extend(child for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and _marked(child))
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def lessons_of(doc: Document) -> tuple[Lesson, ...] | None:
    """The test file on the heap is readable lesson source."""
    return lessons(doc.text)


def open_lesson(lesson: Lesson) -> Template:
    return lesson.template


def inks(lesson: Lesson) -> tuple[Ink, ...] | None:
    return lesson.inks or None


def fill(template: Template, ink: Ink) -> Template | None:
    """Write this ink into one hole that names it. `{a|b}` accepts either
    name and keeps the choice in the resulting text; the other name is not
    erased from the lesson that offered both."""
    pieces: list[str] = []
    cursor = 0
    replaced = False
    for match in _HOLE.finditer(template.text):
        if replaced or ink.name not in match.group(1).split("|"):
            continue
        pieces.append(template.text[cursor:match.start()])
        pieces.append(ink.text)
        cursor = match.end()
        replaced = True
    if not replaced:
        return None
    pieces.append(template.text[cursor:])
    return Template("".join(pieces))


def speak(template: Template) -> Speech | None:
    """A template with no holes left is speech. Holes still open are not."""
    if _HOLE.search(template.text):
        return None
    return Speech(template.text)


def render(template: Template) -> String | None:
    """The request for a finished string. Open slots, including an ambiguous
    `{a|b}`, are satisfied by earlier fills from nearby ink; this returns
    only when one text remains."""
    if _HOLE.search(template.text):
        return None
    return String(template.text)


def _marked(fn: ast.AST) -> bool:
    for dec in getattr(fn, "decorator_list", ()):
        node = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(node, ast.Name) and node.id == "train":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "train":
            return True
    return False


def _constants(fn: ast.AST) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for stmt in getattr(fn, "body", ()):
        target, value = None, None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if (isinstance(target, ast.Name) and isinstance(value, ast.Constant)
                and isinstance(value.value, str)):
            assigned[target.id] = value.value
    return {name: text for name, text in assigned.items() if len(text) >= 2}


def _asserted(fn: ast.AST) -> list[ast.expr]:
    found: list[ast.expr] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "assertEqual" and len(node.args) >= 2:
                found.append(node.args[1])
            elif node.func.attr == "assertIn" and node.args:
                found.append(node.args[0])
        elif (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
              and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
              and node.test.comparators):
            found.append(node.test.comparators[0])
    return found


def _from_function(fn: ast.AST) -> list[Lesson]:
    env = _constants(fn)
    known = tuple(Ink(name, text) for name, text in sorted(env.items()))
    lessons_here: list[Lesson] = []
    for expr in _asserted(fn):
        text = _template_text(expr, env)
        if text is None:
            continue
        holes = _names(text)
        if not holes:
            continue
        used = tuple(ink for ink in known if ink.name in holes)
        lessons_here.append(Lesson(Template(text), used))
    return lessons_here


def _template_text(expr: ast.expr, env: dict[str, str]) -> str | None:
    if isinstance(expr, ast.JoinedStr):
        return _from_fstring(expr)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return _punch(expr.value, env)
    if isinstance(expr, ast.Name) and expr.id in env:
        return _punch(env[expr.id], {k: v for k, v in env.items() if k != expr.id})
    return None


def _from_fstring(expr: ast.JoinedStr) -> str | None:
    parts: list[str] = []
    for piece in expr.values:
        if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
            parts.append(piece.value)
        elif (isinstance(piece, ast.FormattedValue)
              and isinstance(piece.value, ast.Name) and piece.conversion == -1
              and piece.format_spec is None):
            parts.append("{" + piece.value.id + "}")
        else:
            return None
    text = "".join(parts)
    return text if _HOLE.search(text) else None


def _names(text: str) -> set[str]:
    names: set[str] = set()
    for raw in _HOLE.findall(text):
        names.update(raw.split("|"))
    return names


def _labels(env: dict[str, str]) -> list[tuple[str, str]]:
    """One label per distinct value. Two names for one value stay together
    as `{left|right}` rather than being dropped or silently chosen."""
    grouped: dict[str, list[str]] = {}
    for name, value in env.items():
        grouped.setdefault(value, []).append(name)
    labeled = [("|".join(sorted(names)), value) for value, names in grouped.items()]
    labeled.sort(key=lambda item: (-len(item[1]), item[0]))
    return labeled


def _punch(text: str, env: dict[str, str]) -> str | None:
    """Longer assigned values claim their span first, so a short name cannot
    eat the middle of a longer one."""
    spans: list[tuple[int, int, str]] = []
    for label, value in _labels(env):
        start = 0
        while True:
            at = text.find(value, start)
            if at < 0:
                break
            end = at + len(value)
            if not any(at < stop and end > begin for begin, stop, _ in spans):
                spans.append((at, end, label))
            start = at + 1
    if not spans:
        return None
    spans.sort()
    out: list[str] = []
    cursor = 0
    for begin, end, label in spans:
        out.append(text[cursor:begin])
        out.append("{" + label + "}")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _apply(template: Template, inks_for: tuple[Ink, ...]) -> str | None:
    """Reference fill used only to recognize a lesson. Underscore keeps it
    out of the composer's capabilities."""
    text = template.text
    for _ in range(32):
        found = _HOLE.search(text)
        if found is None:
            return text
        names = found.group(1).split("|")
        ink = next((item for item in inks_for if item.name in names), None)
        if ink is None:
            return None
        text = text.replace("{" + ink.name + "}", ink.text, 1)
    return None
