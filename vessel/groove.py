"""Carved hot paths: learned successor dispatch, generated as code.

GOAL.md permits caching a route as an optimization, so long as route memory
never becomes the architecture's intelligence. A groove is exactly that
cache. Its source is generated from learned provenance affinities
(`capability:parameter<producer`), never from a stored path; the composer
takes a groove only while its predictions keep coming true, and returns to
ordinary scored exploration the moment the medium disagrees. Retraining
recarves. The generated function is deliberately straight-line Python —
the shape Python 3.14's interpreter and JIT reward most.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Groove:
    source: str
    follow: object          # generated: follow(producer, attempt) -> result
    table: dict[str, tuple[str, ...]]


def carve(credit: dict[str, float] | None) -> Groove | None:
    """Generate successor dispatch from whatever the workload taught."""
    if not credit:
        return None
    strength: dict[tuple[str, str], float] = {}
    for key, weight in credit.items():
        if "<" not in key or weight <= 0:
            continue
        left, producer = key.split("<", 1)
        capability = left.partition(":")[0]
        if not producer:
            continue
        pair = (producer, capability)      # self-succession is a valid chain
        strength[pair] = max(strength.get(pair, 0.0), weight)
    if not strength:
        return None
    table: dict[str, tuple[str, ...]] = {}
    for producer in sorted({p for p, _ in strength}):
        ordered = sorted(((w, c) for (p, c), w in strength.items()
                          if p == producer), key=lambda it: (-it[0], it[1]))
        table[producer] = tuple(c for _, c in ordered)

    lines = ["def follow(producer, attempt):",
             '    """Generated from learned provenance affinities;'
             ' retraining recarves."""']
    for producer, names in table.items():
        chain = " or ".join(f"attempt({name!r})" for name in names)
        lines.append(f"    if producer == {producer!r}:")
        lines.append(f"        return {chain}")
    lines.append("    return None")
    source = "\n".join(lines) + "\n"
    space: dict = {}
    exec(compile(source, "<groove>", "exec"), space)
    return Groove(source, space["follow"], table)
