"""Experimental composed persistence, alongside the trusted default.

The trusted stdlib path (`Model.save` / `Model.load`) remains the default.
This module adds the self-hosting experiment: the vessel's own snapshot
serialized through the composed writer and recovered through the composed
reader, so the machine can write and read its own credentials. Host-side
file I/O stays host-side — reading bytes and atomically replacing files is
not parsing — while every byte of JSON meaning travels through composition.

`warm_cycle` demonstrates warm self-persistence: a real model's snapshot is
written, re-read, compared with type-sensitive semantic equality, and
returned ready to activate. `cold_read` preserves the slower untrained
experiment: reading a snapshot from a minimal seed, before the learned
credit it contains has been introduced into the active heap — the vessel
reads its own credentials before using them.

Writes go through a scratch file and an atomic host-side replace; the only
real snapshot is never at risk.
"""
from __future__ import annotations

import copy
import os
import time
from pathlib import Path

from .compose import Budget, compose
from .heap import Heap
from .json.read import Json
from .json.write import Observation, ToWrite, _equivalent
from .model import Model
from .world import Document


def _snapshot(model: Model) -> dict:
    """The plain-data state a snapshot persists; also the comparison basis."""
    return copy.deepcopy(model.__dict__)


def _nodes(value) -> int:
    if isinstance(value, dict):
        return 1 + sum(_nodes(k) + _nodes(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return 1 + sum(_nodes(v) for v in value)
    return 1


def _write_budget(shot: dict) -> Budget:
    return Budget(calls=max(4096, _nodes(shot) * 8), patience=0)


def _read_budget(text: str) -> Budget:
    return Budget(calls=max(4096, len(text) * 3), patience=0)


def write_snapshot(model: Model, path: str | Path, *,
                   credit: dict | None = None,
                   budget: Budget | None = None) -> dict:
    """Serialize a model's snapshot through the composed writer and replace
    the target atomically. Returns a measurement report with the trace."""
    shot = _snapshot(model)
    target = Path(path)
    heap = Heap("persist-write")
    heap.add(ToWrite(shot, target.name), "request")
    began = time.perf_counter()
    outcome = compose(Observation, heap, credit=credit,
                      budget=budget or _write_budget(shot))
    elapsed = time.perf_counter() - began
    text = outcome.value.text
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(target.name + ".part")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, target)        # atomic: the old snapshot survives
    return {"bytes": len(text.encode("utf-8")),
            "elapsed": round(elapsed, 3),
            "counters": dict(outcome.trace.counters),
            "heap": len(heap),
            "credit_active": bool(credit),
            "trace": outcome.trace}


def read_snapshot(path: str | Path, *, credit: dict | None = None,
                  budget: Budget | None = None) -> tuple:
    """Read a snapshot through the composed reader. Returns (model, report)."""
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    heap = Heap("persist-read")
    heap.add(Document(text, source.name), "document")
    began = time.perf_counter()
    outcome = compose(Json, heap, credit=credit,
                      budget=budget or _read_budget(text))
    elapsed = time.perf_counter() - began
    data = outcome.value.value
    model = Model(**{k: v for k, v in data.items()
                     if k in Model.__dataclass_fields__})
    report = {"bytes": len(text.encode("utf-8")),
              "elapsed": round(elapsed, 3),
              "counters": dict(outcome.trace.counters),
              "heap": len(heap),
              "credit_active": bool(credit),
              "trace": outcome.trace}
    return model, report


def warm_cycle(model: Model, path: str | Path, *,
               credit: dict | None = None) -> dict:
    """Warm self-persistence: write a real model's snapshot through the
    composed writer, read it back through the composed reader, and compare
    with type-sensitive semantic equality. The rebuilt model is returned
    ready for activation."""
    wrote = write_snapshot(model, path, credit=credit)
    rebuilt, read = read_snapshot(path, credit=credit)
    return {"equal": _equivalent(_snapshot(model), _snapshot(rebuilt)),
            "wrote": wrote, "read": read, "model": rebuilt}


def cold_read(path: str | Path) -> tuple:
    """The untrained self-read experiment: a minimal seed — no learned
    credit — reads the snapshot before the affinities it contains are
    active. Returns (model, report); the caller verifies externally, then
    introduces the reconstructed credit into a live heap and navigates."""
    return read_snapshot(path, credit=None)
