"""One observational fixed point.

A cycle reabsorbs `@train` source, refines credit once per template, renders
a held-out ink the lesson never contained, and writes that observation
through composed JSON. Unmarked files stay off the heap. The next cycle
reads the same world again. What is compared is the normalized observation,
not heap identities or routes.

The cutter, the reference fill, and host file I/O are trusted. They are not
the journey. Cold bootstrap of the vessel, and the composer hosting its own
cutter, are separate claims and are not made here.
"""
from __future__ import annotations

import json
from pathlib import Path

from .compose import Budget, Missing, compose
from .heap import Heap
from .json.read import Json
from .json.write import Observation, ToWrite, _equivalent
from .learn import reward_once
from .model import Model
from .template import (Ink, String, Template, _apply, lessons, marked_form,
                       render)
from .world import Document

_FIELDS = ("templates", "structure", "held", "passed", "credit",
           "indexed", "unmarked")


def classify(forms: list[dict]) -> str:
    """stable, improving, drifting, oscillating, or blocked.

    Matching observations are stable only when the held-out render also
    passed. A repeated wrong observation is blocked. Period 2 is reported
    as oscillation rather than collapsed to one of the forms.
    """
    if not forms:
        return "blocked"
    keys = [canonical(form) for form in forms]
    if (len(keys) >= 3 and keys[-1] == keys[-3] and keys[-1] != keys[-2]):
        return "oscillating"
    passed = [bool(form.get("passed")) for form in forms]
    if len(keys) >= 2 and keys[-1] == keys[-2] and passed[-1]:
        return "stable"
    if len(passed) >= 2 and not passed[-2] and passed[-1]:
        return "improving"
    if len(keys) >= 2 and keys[-1] != keys[-2]:
        return "drifting"
    return "blocked"


def period_of(forms: list[dict]) -> int | None:
    """The repeating distance, when the latest form is an earlier one."""
    keys = [canonical(form) for form in forms]
    if len(keys) >= 3 and keys[-1] == keys[-3] and keys[-1] != keys[-2]:
        return 2
    return None


def reproduction(counts: list[int]) -> str | None:
    """One more copy of the same text each cycle is a fixed point of its own."""
    if (len(counts) >= 2
            and all(b == a + 1 and a >= 1 for a, b in zip(counts, counts[1:]))):
        return "self-reproducing"
    return None


def departures(previous: set[str], still_present: set[str],
               current: set[str]) -> tuple[dict, ...]:
    """A name missing after a rebuild is not the same event as a name the
    rewrite removed while its source was still there."""
    notes = []
    for name in sorted(previous - current):
        kind = ("removed-by-rewrite" if name in still_present
                else "not-reabsorbed")
        notes.append({"name": name, "kind": kind})
    return tuple(notes)


def canonical(form: dict) -> str:
    """Semantic JSON of one observation. Key order is not part of the form.
    This comparison sits outside the composed route."""
    return json.dumps({key: form.get(key) for key in _FIELDS},
                      sort_keys=True, ensure_ascii=False)


def run(root: Path, probe: Ink, report_path: Path | None = None) -> dict:
    """Two cycles on `root`. `probe` is the held-out ink, not a file."""
    model = Model()
    cycles = [cycle(root, model, probe) for _ in range(2)]
    forms = [item["form"] for item in cycles]
    verdict = classify(forms)
    claims = {
        "source_reabsorption": all(item["reabsorbed_ok"] for item in cycles),
        "template_transfer": all(item["form"]["passed"] for item in cycles),
        "snapshot_round_trip": all(item["snapshot"]["warm"]
                                   and item["snapshot"]["cold"]
                                   for item in cycles),
        "warm_reconstruction": all(item["snapshot"]["warm"] for item in cycles),
        "cold_bootstrap": False,
        "composer_self_hosting": False,
    }
    result = {
        "verdict": verdict,
        "period": period_of(forms),
        "reproduction": reproduction([item["copies"] for item in cycles]),
        "departures": list(departures(
            set(cycles[0]["form"]["indexed"]),
            set(cycles[1]["form"]["indexed"]),
            set(cycles[1]["form"]["indexed"]))),
        "claims": claims,
        "trusted": [
            "the AST cutter that finds @train and punches slots",
            "the reference fill that states the expected held-out string",
            "host file I/O",
            "stdlib json, used only to compare observations outside the route",
        ],
        "not_claimed": [
            "cold bootstrap of the vessel from the snapshot",
            "the composer hosting its own cutter or grammar",
        ],
        "cycles": cycles,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(result), encoding="utf-8")
    return result


def cycle(root: Path, model: Model, probe: Ink) -> dict:
    """Reabsorb marked files, render the probe, snapshot the observation."""
    found = _read(root)
    reabsorbed: list[str] = []
    reabsorbed_ok = True
    traces = []
    for lesson, source, name in found["marked"]:
        expected = _apply(lesson.template, lesson.inks)
        produced, trace = _ask(String, _document(source, name), model.credit,
                               calls=64, patience=8)
        journey = trace.pop("trace")
        traces.append({"kind": "reabsorb", "file": name, **trace})
        text = produced.text if isinstance(produced, String) else None
        reabsorbed.append(text or "")
        if text != expected or expected is None or journey is None:
            reabsorbed_ok = False
            continue
        reward_once(model, journey, 1.0, "template:" + lesson.template.text)
    template = _for_probe(found["marked"], probe)
    held_text = None
    held_trace: dict = {}
    training = None
    if template is not None:
        training = _apply(template, _training_inks(found["marked"], template))
        produced, held_trace = _ask(String, _inked(template, probe),
                                    model.credit, calls=32, patience=4)
        held_trace.pop("trace", None)
        held_text = produced.text if isinstance(produced, String) else None
        held_trace = {"kind": "held-out", **held_trace}
    passed = (held_text is not None and template is not None
              and probe.text not in template.text
              and held_text != training
              and held_text == _apply(template, (probe,)))
    form = {
        "templates": found["templates"],
        "structure": found["structure"],
        "held": held_text,
        "passed": passed,
        "credit": [[key, model.credit[key]]
                   for key in sorted(model.credit)],
        "indexed": found["indexed"],
        "unmarked": found["unmarked"],
    }
    return {
        "form": form,
        "reabsorbed": reabsorbed,
        "reabsorbed_ok": reabsorbed_ok and bool(reabsorbed),
        "copies": len(found["templates"]),
        "seen": list(model.seen),
        "traces": traces + ([held_trace] if held_trace else []),
        "snapshot": _snapshot(_record(form), model.credit),
    }


def render_report(result: dict) -> str:
    """The cycles, the normal form, and which claims were actually run."""
    lines = [
        "# Observational fixed point",
        "",
        f"Verdict: **{result['verdict']}**.",
        "",
        "Two cycles reabsorbed the same marked source. Observations are",
        "compared as semantic records. Routes and heap identities are traces,",
        "kept beside the record, and are not required to match.",
        "",
        "## Normal form",
        "",
    ]
    form = result["cycles"][-1]["form"]
    lines.append(f"- Templates: {form['templates']}")
    lines.append(f"- Held-out render: {form['held']!r} "
                 f"(passed: {form['passed']})")
    lines.append(f"- Indexed: {form['indexed']}")
    lines.append(f"- Unmarked, not indexed: {form['unmarked']}")
    lines.append(f"- Credit entries: {len(form['credit'])}")
    lines.append("- Marked-test structure is an AST dump. Whitespace is not "
                 "part of it.")
    lines.append("- `{left|right}` is a retained slot when two names share "
                 "one value. The experiment does not pick one.")
    lines.extend(["", "## Cycles", ""])
    previous = None
    for index, item in enumerate(result["cycles"], start=1):
        same = previous is not None and canonical(item["form"]) == canonical(previous)
        lines.append(
            f"- Cycle {index}: reabsorbed {item['reabsorbed']}, "
            f"held {item['form']['held']!r}, "
            f"templates {item['copies']}, seen {item['seen']}, "
            f"snapshot warm {item['snapshot']['warm']} / "
            f"cold {item['snapshot']['cold']}, "
            f"form {'unchanged' if same else 'recorded'}.")
        for trace in item["traces"]:
            if not trace:
                continue
            lines.append(
                f"  - {trace.get('kind')}: called "
                f"{' -> '.join(trace.get('route') or [])}; "
                f"winner {trace.get('winner')}; "
                f"ancestry {' <- '.join(trace.get('ancestry') or [])}")
            text = item["snapshot"].get("text")
            if text and trace is item["traces"][-1]:
                lines.append(f"  - snapshot: {text}")
        previous = item["form"]
    lines.extend([
        "",
        "## Dynamics that did not fire",
        "",
        f"- Oscillation period: {result['period']!r}. "
        "A later run whose form returns to an earlier one is reported "
        "as that period, and both forms are kept.",
        f"- Reproduction: {result['reproduction']!r}. "
        "A text that gains one copy of itself each cycle would be a "
        "self-reproducing fixed point, not a duplicate to delete.",
        f"- Departures: {result['departures'] or 'none'}. "
        "A name absent because the source no longer contains it is "
        "not-reabsorbed. A name absent while its source remains is "
        "removed-by-rewrite.",
        "",
        "## Claims",
        "",
    ])
    for name, value in result["claims"].items():
        lines.append(f"- {name}: {value}")
    lines.extend(["", "## Trusted, and not claimed", ""])
    for item in result["trusted"]:
        lines.append(f"- Trusted: {item}")
    for item in result["not_claimed"]:
        lines.append(f"- Not claimed: {item}")
    lines.extend([
        "",
        "The snapshot is the templates, the held-out render, and the index. "
        "Credit and the AST form are compared in memory; writing them out "
        "would only repeat the same record in a larger shape. The snapshot "
        "is read back warm (with this cycle's credit) and cold (with none). "
        "That is a round trip of the record. It is not a cold start of the "
        "vessel, and the cutter that cut the lesson is still trusted code.",
        "",
    ])
    return "\n".join(lines)


def _read(root: Path) -> dict:
    marked = []
    unmarked = []
    templates: dict[str, object] = {}
    structure = []
    indexed = []
    for path in sorted(root.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        found = lessons(source)
        if not found:
            unmarked.append(path.name)
            continue
        indexed.append(path.name)
        form = marked_form(source)
        if form and form not in structure:
            structure.append(form)
        for lesson in found:
            if lesson.template.text not in templates:
                templates[lesson.template.text] = lesson
                marked.append((lesson, source, path.name))
    return {
        "marked": marked,
        "templates": sorted(templates),
        "structure": structure,
        "indexed": indexed,
        "unmarked": unmarked,
    }


def _for_probe(marked, probe: Ink) -> Template | None:
    for lesson, _source, _name in marked:
        if probe.name in lesson.template.text:
            return lesson.template
    return None


def _training_inks(marked, template: Template) -> tuple[Ink, ...]:
    for lesson, _source, _name in marked:
        if lesson.template.text == template.text:
            return lesson.inks
    return ()


def _document(source: str, name: str) -> Heap:
    heap = Heap("reabsorb")
    heap.add(Document(source, name), "document")
    return heap


def _inked(template: Template, probe: Ink) -> Heap:
    heap = Heap("held")
    heap.add(template, "template")
    heap.add(probe, "ink")
    return heap


def _ask(goal, heap: Heap, credit, *, calls: int, patience: int):
    try:
        outcome = compose(goal, heap, credit=credit,
                          budget=Budget(calls=calls, patience=patience))
    except Missing:
        return None, {"route": [], "winner": None, "ancestry": [],
                      "trace": None}
    return outcome.value, {**_compact(outcome.trace), "trace": outcome.trace}


def _compact(trace) -> dict:
    calls = [event["capability"] for event in trace.events
             if event["kind"] == "call"]
    winner = trace.winner or {}
    return {
        "route": list(dict.fromkeys(calls)),
        "winner": winner.get("producer"),
        "ancestry": [item["role"] for item in winner.get("ancestry", [])],
    }


def _record(form: dict) -> dict:
    """The part of an observation that is written. Credit and the AST dump
    stay in the compared form; they are not a second copy of the lesson."""
    return {
        "templates": form["templates"],
        "held": form["held"],
        "passed": form["passed"],
        "indexed": form["indexed"],
        "unmarked": form["unmarked"],
    }


def _snapshot(form: dict, credit: dict) -> dict:
    """Write and read the observation. Failure is a false claim, not a guess."""
    try:
        heap = Heap("snapshot")
        heap.add(ToWrite(form, "fixedpoint.json", True), "request")
        observed = compose(Observation, heap, credit=credit,
                           budget=Budget(calls=512)).value
    except Missing:
        return {"text": "", "warm": False, "cold": False}
    warm = _read_back(observed.text, credit)
    cold = _read_back(observed.text, None)
    return {
        "text": observed.text,
        "warm": _equivalent(warm, form),
        "cold": _equivalent(cold, form),
    }


def _read_back(text: str, credit):
    heap = Heap("snapshot-read")
    heap.add(Document(text, "fixedpoint.json"), "document")
    try:
        outcome = compose(Json, heap, credit=credit,
                          budget=Budget(calls=1024))
    except Missing:
        return None
    return outcome.value.value
