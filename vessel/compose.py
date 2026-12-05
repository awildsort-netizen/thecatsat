"""Bounded, situated composition of ordinary annotated functions.

No registration: capabilities are discovered from modules by annotation —
by default, from the modules that define what is on the heap and what is
sought, so definition locality itself does the wiring. The composer explores
from the current heap with a local horizon. Products re-enter the medium and
can make further interactions applicable, so loops emerge from heap evolution
rather than written control flow. A capability returning None means "not
applicable here"; a product the live heap already knows is no new
information. A single product of the same type as exactly one of its parents
supersedes that parent — succession, not accumulation. Only rounds in which
nothing new is even attempted count as stalled repetition.
"""
from __future__ import annotations

import inspect
import itertools
import math
import sys
from dataclasses import dataclass, field, is_dataclass
from functools import lru_cache
from typing import Any, get_type_hints

from .heap import Entity, Heap, terms
from .groove import carve
from .score import (Context, Score, absence, compatible, measure_signature,
                    overlap, provides, proximity, type_fits, unwrap_optional)


class Missing(RuntimeError):
    """No reachable local composition satisfies the request."""

    def __init__(self, message: str, trace: "Trace | None" = None):
        super().__init__(message)
        self.trace = trace


class Stalled(Missing):
    """Interactions repeated without producing new information."""


class Exhausted(Missing):
    """A resource budget ended the exploration; satisfiability is unknown."""


@dataclass(frozen=True)
class Capability:
    """An ordinary annotated function, discovered rather than registered."""
    name: str
    fn: Any
    params: tuple[tuple[str, Any], ...]
    returns: Any
    module: str
    body_terms: frozenset[str]
    anatomy: tuple[tuple[str, Any, bool], ...] = ()  # (name, core, optional)

    @property
    def returns_core(self) -> Any:
        return unwrap_optional(self.returns)[0]


@dataclass(frozen=True)
class Constant:
    """A module-level scalar: locality and a name are its evidence."""
    name: str
    value: Any
    module: str


@dataclass
class Budget:
    """Explicit resources; exploration is deliberately incomplete."""
    calls: int = 256
    horizon: int = 12       # candidates considered per parameter
    alternatives: int = 144  # binding combinations scanned per capability
    fanout: int = 24        # products accepted from one collection result
    patience: int = 12      # extra rounds after the latest goal candidate
    events: int = 4000      # trace length bound
    locality: bool = False  # mix focused-region candidates into the horizon
    horizons: int = 2       # bounded candidate windows when no goal is found


def discover(*modules) -> tuple[tuple[Capability, ...], tuple[Constant, ...]]:
    """Annotated public functions and scalar constants, no boilerplate."""
    caps: list[Capability] = []
    consts: list[Constant] = []
    for module in modules:
        short = module.__name__.rsplit(".", 1)[-1]
        for name, obj in vars(module).items():
            if name.startswith("_"):
                continue
            if inspect.isfunction(obj) and obj.__module__ == module.__name__:
                try:
                    hints = get_type_hints(obj)
                except Exception:
                    continue
                if hints.get("return") in (None, type(None)):
                    continue   # a function that can produce nothing is not a capability
                sig = inspect.signature(obj)
                if any(p.name not in hints for p in sig.parameters.values()):
                    continue
                if measure_signature(hints, tuple(sig.parameters)):
                    continue   # a measure scores a binding; it is not a product
                params = tuple((p, hints[p]) for p in sig.parameters)
                anatomy = tuple((p, *unwrap_optional(a)) for p, a in params)
                code = obj.__code__
                body = frozenset().union(terms(name),
                                         *(terms(n) for n in code.co_names),
                                         *(terms(n) for n in code.co_varnames))
                caps.append(Capability(name, obj, params, hints["return"],
                                       short, body, anatomy))
            elif (isinstance(obj, (str, int, float)) and not isinstance(obj, bool)
                  and name.islower()):
                consts.append(Constant(name, obj, short))
    return tuple(caps), tuple(consts)


@lru_cache(maxsize=64)
def _nearby(module_names: tuple[str, ...]):
    return discover(*(sys.modules[name] for name in module_names
                      if name in sys.modules))


def _module_names(heap: Heap, goal: Any) -> tuple[str, ...]:
    names = [type(entity.value).__module__ for entity in heap.live()]
    names.append(getattr(goal, "__module__", "builtins"))
    return tuple(dict.fromkeys(n for n in names if n != "builtins"))


def neighborhood(heap: Heap, goal: Any):
    """Capabilities near the situation: whatever is defined alongside the
    objects presently on the heap and the thing being sought. File location
    is evidence; nothing needs declaring."""
    return _nearby(_module_names(heap, goal))


def distances(caps: tuple[Capability, ...], goal: Any) -> dict[str, float]:
    """Terrain: how many hops a capability's product is from the goal type.
    Computed from signatures only; it is geometry, not a memorized route."""
    dist = {c.name: (0.0 if any(type_fits(p, goal)
                                for p in provides(c.returns_core))
                     else math.inf) for c in caps}
    changed = True
    while changed:
        changed = False
        for cap in caps:
            feeds = [dist[other.name] + 1 for other in caps
                     if dist[other.name] < math.inf
                     and any(type_fits(p, core)
                             for p in provides(cap.returns_core)
                             for _, core, _ in other.anatomy)]
            best = min(feeds, default=math.inf)
            if best < dist[cap.name]:
                dist[cap.name] = best
                changed = True
    return dist


def preview(value: Any, limit: int = 90) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


class Trace:
    """The journey: regions revealed, candidates, scores, heap changes,
    rejections, backtracking and why the winner won."""

    def __init__(self, goal: Any, scope: str, limit: int = 4000):
        self.goal = getattr(goal, "__name__", str(goal))
        self.scope = scope
        self.limit = limit
        self.events: list[dict] = []
        self.counters = {"calls": 0, "considered": 0, "widest": 0,
                         "rejected": 0, "no_information": 0, "products": 0,
                         "groove": 0}
        self.winner: dict | None = None

    def note(self, kind: str, **data) -> None:
        if len(self.events) < self.limit:
            self.events.append({"kind": kind, **data})

    def as_dict(self) -> dict:
        return {"goal": self.goal, "scope": self.scope,
                "counters": self.counters, "winner": self.winner,
                "events": self.events}


@dataclass(frozen=True)
class Outcome:
    entity: Entity
    trace: Trace

    @property
    def value(self) -> Any:
        return self.entity.value


def _succeeded(parents: tuple[Entity, ...], product: Any) -> Entity | None:
    """A single product of the same type as exactly one of its parents is
    that parent's successor: the journey moved on, the consumed state is no
    longer part of the live situation. Lineage stays visible; this is how
    inactive chain states retire instead of crowding every later horizon."""
    kin = [p for p in parents if type(p.value) is type(product)]
    return kin[0] if len(kin) == 1 else None


# ---------------------------------------------------------------- binding

@dataclass(frozen=True)
class Bound:
    """One parameter filled: by an entity, a constant, or absence."""
    parameter: str
    source: Any          # Entity | Constant | None
    score: Score

    def key(self) -> Any:
        if isinstance(self.source, Entity):
            return self.source.ident
        if isinstance(self.source, Constant):
            return ("const", self.source.name)
        return "absent"


def _candidates(parameter: str, core: Any, allows_none: bool, cap: Capability,
                heap: Heap, consts: tuple[Constant, ...], ctx: Context,
                budget: Budget, trace: Trace, window: int = 0) -> list[Bound]:
    size = budget.horizon * (window + 1)
    pool = (heap.nearby(core, size, ctx.focus_regions)
            if budget.locality else heap.recent(core, size))
    start = budget.horizon * window
    pool = pool[start:start + budget.horizon] or pool[:budget.horizon]
    found = [Bound(parameter, e, proximity(e, parameter, core, cap, ctx))
             for e in pool]
    for const in consts:
        if compatible(const.value, core):
            agreement = overlap(terms(parameter), terms(const.name))
            locality = 1.0 if const.module == cap.module else 0.0
            found.append(Bound(parameter, const, Score((
                ("type", 0.8), ("name", agreement), ("region", locality),
                ("credit", ctx.credit.get(f"role={const.name}", 0.0))))))
    found.sort(key=lambda b: b.score.total, reverse=True)
    trace.counters["considered"] += len(found)
    trace.counters["widest"] = max(trace.counters.get("widest", 0), len(found))
    if allows_none:
        found.append(Bound(parameter, None, absence(parameter)))
    return found[:budget.horizon]


def _bindings(cap: Capability, heap: Heap, consts: tuple[Constant, ...],
              ctx: Context, budget: Budget, attempted: set, trace: Trace,
              window: int = 0):
    """Best unattempted binding combination for this capability, if any."""
    per_param: list[list[Bound]] = []
    for parameter, core, allows_none in cap.anatomy:
        options = _candidates(parameter, core, allows_none, cap, heap, consts,
                              ctx, budget, trace, window)
        if not options:
            return None
        per_param.append(options)
    combos = sorted(itertools.product(*per_param),
                    key=lambda bs: sum(b.score.total for b in bs), reverse=True)
    for combo in itertools.islice(combos, budget.alternatives):
        key = (cap.name, tuple(b.key() for b in combo))
        if key not in attempted:
            return key, combo
    return None


# ---------------------------------------------------------------- composing

def compose(goal: Any, heap: Heap, caps: tuple[Capability, ...] | None = None,
            consts: tuple[Constant, ...] | None = None, *,
            credit: dict[str, float] | None = None,
            accept=None, budget: Budget | None = None) -> Outcome:
    """Explore from the current heap until an acceptable goal value exists."""
    roaming = caps is None    # the neighborhood may grow as the heap evolves
    pinned = consts is not None
    names: tuple[str, ...] = ()
    if roaming:
        names = _module_names(heap, goal)
        caps, found = _nearby(names)
        consts = found if consts is None else consts
    consts = consts or ()
    budget = budget or Budget()
    accept = accept or (lambda value: True)
    ctx = Context.of(heap, credit)
    anchor = heap.focus_terms()          # the situation as requested
    trace = Trace(goal, heap.scope, budget.events)
    terrain = distances(caps, goal)
    attempted: set = set()
    const_entities: dict[str, Entity] = {}
    stalled_rounds = 0
    patience = budget.patience
    seen_goals = 0
    window = 0
    lane = carve(ctx.credit)         # carved hot paths, if anything is learned
    by_name = {cap.name: cap for cap in caps}
    streak = 0
    trail: Entity | None = None

    def widen() -> None:
        """A product from a new module entered the medium: previously
        unreachable interactions come within the horizon, and the terrain
        is resurveyed."""
        nonlocal names, caps, consts, terrain, by_name
        if not roaming:
            return
        grown_names = _module_names(heap, goal)
        if grown_names == names:
            return
        names = grown_names
        caps, grown = _nearby(names)
        if not pinned:
            consts = grown
        terrain = distances(caps, goal)
        by_name = {cap.name: cap for cap in caps}
        trace.note("neighborhood", modules=list(names))

    def materialize(bound: Bound) -> tuple[Any, Entity | None]:
        if isinstance(bound.source, Entity):
            return bound.source.value, bound.source
        if isinstance(bound.source, Constant):
            const = bound.source
            if const.name not in const_entities:
                const_entities[const.name] = heap.add(
                    const.value, const.name, regions={const.module},
                    producer="constant")
                trace.note("constant", name=const.name, module=const.module)
            return const.value, const_entities[const.name]
        return None, None

    def finished() -> Outcome | None:
        goals = [e for e in heap.recent(goal, 64) if accept(e.value)]
        if not goals:
            return None
        ranked = []
        for e in goals:
            parts = (("credit", ctx.credit.get(e.producer or "", 0.0)),
                     ("focus", overlap(e.term_set(), anchor)),
                     ("recency", 1.0 / (1.0 + heap.tick - e.tick)))
            ranked.append((Score(parts), e))
        ranked.sort(key=lambda pair: (-pair[0].total, pair[1].ident))
        best_score, best = ranked[0]
        trace.winner = {
            "ident": best.ident, "role": best.role, "producer": best.producer,
            "regions": sorted(best.regions), "score": best_score.as_dict(),
            "ancestry": [{"ident": a.ident, "role": a.role,
                          "producer": a.producer}
                         for a in heap.ancestry(best)],
            "over": [{"ident": e.ident, "producer": e.producer,
                      "score": s.as_dict()} for s, e in ranked[1:4]],
            "reason": f"best of {len(ranked)} candidate(s) by producer credit,"
                      " request overlap and recency",
        }
        trace.note("won", ident=best.ident, producer=best.producer)
        return Outcome(best, trace)

    def ride() -> None:
        """Take the carved groove while its predictions keep coming true.
        Full provenance, digests, budget and trace are preserved; the first
        disagreement hands control back to scored exploration."""
        nonlocal trail, streak
        current = trail
        taken = 0
        pins: dict[tuple[str, str], tuple[Any, Entity | None] | None] = {}
        trace.note("groove", producer=current.producer,
                   successors=list(lane.table.get(current.producer, ())))

        def attempt(name: str):
            nonlocal taken
            cap = by_name.get(name)
            if cap is None or trace.counters["calls"] >= budget.calls:
                return None
            arguments, parents, keys = [], [], []
            chained = False
            for parameter, core, allows_none in cap.anatomy:
                if not chained and compatible(current.value, core):
                    arguments.append(current.value)
                    parents.append(current)
                    keys.append(current.ident)
                    chained = True
                    continue
                slot = (name, parameter)
                if slot not in pins:
                    options = _candidates(parameter, core, allows_none, cap,
                                          heap, consts, ctx, budget, trace)
                    pins[slot] = (materialize(options[0]) if options else None)
                pin = pins[slot]
                if pin is None:
                    return None
                arguments.append(pin[0])
                if pin[1] is not None:
                    parents.append(pin[1])
                keys.append(pin[1].ident if pin[1] is not None else "absent")
            if not chained:
                return None
            key = (cap.name, tuple(keys))
            if key in attempted:
                return None
            attempted.add(key)
            trace.counters["calls"] += 1
            result = cap.fn(*arguments)
            if result is None or isinstance(result, (list, tuple)):
                return None    # collections return to the general rounds
            if heap.knows(result):
                return None
            entity = heap.derive(result, type(result).__name__.lower(),
                                 tuple(parents), cap.name, extra=(cap.module,))
            spent = _succeeded(tuple(parents), result)
            if spent is not None:
                heap.retire(spent)
            heap.advance()
            taken += 1
            trace.counters["products"] += 1
            trace.counters["groove"] += 1
            trace.note("ridden", capability=cap.name, ident=entity.ident,
                       value=preview(entity.value))
            return entity

        while (taken < 128 and trace.counters["calls"] < budget.calls
               and not (compatible(current.value, goal)
                        and accept(current.value))):
            widen()
            found = lane.follow(current.producer, attempt)
            if found is None:
                break
            current = found
        trail = current
        if taken == 0:
            streak = 0

    while True:
        ctx.refresh()
        goals_now = sum(1 for e in heap.recent(goal, 64) if accept(e.value))
        if goals_now:
            # Candidates exist; linger while nearby interactions keep offering
            # new ones, then choose. Multiple compositions are considered
            # without enumerating the space.
            if goals_now > seen_goals:
                seen_goals = goals_now
                patience = budget.patience
            if patience <= 0 or trace.counters["calls"] >= budget.calls:
                return finished()
            patience -= 1
        elif trace.counters["calls"] >= budget.calls:
            raise Exhausted(f"budget spent before {trace.goal} was reached", trace)

        agenda = []
        tried_before = len(attempted)
        for cap in caps:
            found = _bindings(cap, heap, consts, ctx, budget, attempted, trace,
                              window)
            if not found:
                continue
            key, combo = found
            closeness = (0.1 if math.isinf(terrain[cap.name])
                         else 1.5 / (1.0 + terrain[cap.name]))
            quality = (sum(b.score.total for b in combo) / len(combo)
                       if combo else 0.0)
            promise = (closeness + ctx.credit.get(cap.name, 0.0)
                       + 0.3 * overlap(cap.body_terms, ctx.focus) + quality)
            agenda.append((promise, cap, key, combo))
        if not agenda:
            done = finished()
            if done is not None:
                return done
            if window + 1 < budget.horizons:
                window += 1
                trace.note("horizon", window=window, size=budget.horizon)
                continue
            kind = Stalled if stalled_rounds else Missing
            raise kind(f"no local interaction can reach {trace.goal}"
                       + (" (repetition without progress)" if stalled_rounds
                          else ""), trace)
        agenda.sort(key=lambda item: item[0], reverse=True)
        trace.note("round", tick=heap.tick,
                   agenda=[{"capability": c.name, "promise": round(p, 3)}
                           for p, c, _, _ in agenda[:6]])

        progressed = False
        for promise, cap, key, combo in agenda:
            if key in attempted:
                continue
            attempted.add(key)
            arguments, parents = [], []
            for bound in combo:
                value, entity = materialize(bound)
                arguments.append(value)
                if entity is not None:
                    parents.append(entity)
            trace.counters["calls"] += 1
            trace.note("call", capability=cap.name, promise=round(promise, 3),
                       bindings=[{"parameter": b.parameter,
                                  "source": (b.source.role
                                             if isinstance(b.source, Entity)
                                             else getattr(b.source, "name",
                                                          "absent")),
                                  "ident": (b.source.ident
                                            if isinstance(b.source, Entity)
                                            else None),
                                  "score": b.score.as_dict()} for b in combo])
            result = cap.fn(*arguments)
            if result is None:
                trace.counters["rejected"] += 1
                trace.note("rejected", capability=cap.name,
                           reason="not applicable here (returned None)")
                continue
            products = (list(result)[:budget.fanout]
                        if isinstance(result, (list, tuple))
                        and result and all(is_dataclass(v) for v in result)
                        else [result])
            via = [[b.parameter,
                    (b.source.role if isinstance(b.source, Entity)
                     else getattr(b.source, "name", "absent")),
                    (b.source.producer if isinstance(b.source, Entity)
                     else "constant" if b.source is not None else None)]
                   for b in combo]
            fresh = []
            for product in products:
                if heap.knows(product):
                    trace.counters["no_information"] += 1
                    trace.note("no_information", capability=cap.name,
                               product=preview(product))
                    continue
                entity = heap.derive(product,
                                     type(product).__name__.lower(),
                                     tuple(parents), cap.name,
                                     extra=(cap.module,))
                fresh.append(entity)
                trace.counters["products"] += 1
                trace.note("product", ident=entity.ident, role=entity.role,
                           producer=cap.name, via=via,
                           regions=sorted(entity.regions),
                           parents=list(entity.parents),
                           value=preview(product))
            if fresh:
                window = 0
                if len(fresh) == 1 and len(products) == 1:
                    spent = _succeeded(tuple(parents), fresh[0].value)
                    if spent is not None:
                        heap.retire(spent)
                        trace.note("superseded", ident=spent.ident,
                                   by=fresh[0].ident)
                heap.advance()
                progressed = True
                widen()
                if lane is not None and len(fresh) == 1:
                    confirmed = (trail is not None and cap.name in
                                 lane.table.get(trail.producer or "", ()))
                    streak = streak + 1 if confirmed else 0
                    trail = fresh[0]
                else:
                    streak, trail = 0, None
                break
            # otherwise backtrack to the next agenda item
            trace.note("backtrack", after=cap.name)
            if trace.counters["calls"] >= budget.calls:
                break
        if progressed and lane is not None and trail is not None and streak >= 3:
            ride()
        stalled_rounds = 0 if progressed else stalled_rounds + 1
        if stalled_rounds > 1 and len(attempted) == tried_before:
            # Not one new interaction was even attempted: the local frontier
            # repeats without new information. A round that still sifted
            # fresh binding combinations is exploration, not repetition.
            done = finished()
            if done:
                return done
            raise Stalled(f"interactions repeat without new information before"
                          f" {trace.goal}", trace)
