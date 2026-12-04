"""Bounded, execution-guided composition of ordinary annotated Python callables.

Functions must be pure and trusted. Re-entry is ordinary dataflow: a new value
can feed a function already in its ancestry. Only repeated *states* are stalled.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, fields, is_dataclass
from difflib import SequenceMatcher
import inspect
import heapq
import itertools
import math
import re
import textwrap
import time
import types
from typing import Any, Union, get_args, get_origin, get_type_hints

from .heap import Heap, Handle, element_types, provided_types, preview


class Missing(RuntimeError):
    """No reachable local composition satisfies the requested signature."""


class Ambiguous(RuntimeError):
    """Distinct results have indistinguishable evidence."""


class Stalled(Missing):
    """Re-entry repeated a state without reaching the goal."""


class Exhausted(Missing):
    """A search budget was reached; satisfiability remains unknown."""


def terms(name):
    return set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()))


def compatible(value, annotation):
    if annotation is Any:
        return True
    if annotation is None:
        annotation = type(None)
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return any(compatible(value, t) for t in get_args(annotation))
    if origin in (list, tuple, dict, set):
        if not isinstance(value, origin):
            return False
        args = get_args(annotation)
        if not args:
            return True
        if origin is dict:
            return all(compatible(k, args[0]) and compatible(v, args[1]) for k, v in value.items())
        if origin is tuple and len(args) > 1 and args[1] is not Ellipsis:
            return len(value) == len(args) and all(compatible(v, t) for v, t in zip(value, args))
        return all(compatible(v, args[0]) for v in value)
    try:
        # bool is not a suitable numeric configuration value just because Python
        # makes it a subclass of int.
        return isinstance(value, annotation) and not (annotation in (int, float) and isinstance(value, bool))
    except TypeError:
        return False


def type_fits(produced, wanted):
    if wanted is Any or produced == wanted:
        return True
    if get_origin(wanted) in (Union, types.UnionType):
        return any(type_fits(produced, t) for t in get_args(wanted))
    if get_origin(produced) in (Union, types.UnionType):
        return any(type_fits(t, wanted) for t in get_args(produced))
    try:
        return issubclass(produced, wanted)
    except TypeError:
        return False


def type_provides(produced, wanted):
    available = (produced,) if wanted in (Any, object) else provided_types(produced)
    return any(type_fits(annotation, wanted) for annotation in available)


def fingerprint(value, limit=32):
    """Stable structural identity, including objects with nested collections."""
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__, tuple((f.name, fingerprint(getattr(value, f.name), limit)) for f in fields(value)[:limit]))
    if isinstance(value, dict):
        part = tuple(sorted((repr(k), fingerprint(v, limit)) for k, v in itertools.islice(value.items(), limit)))
        return ("dict", len(value), part, id(value) if limit is not None and len(value) > limit else None)
    if isinstance(value, (list, tuple)):
        size = len(value) if limit is None else min(len(value), limit)
        return (type(value).__name__, len(value), tuple(fingerprint(value[i], limit) for i in range(size)),
                id(value) if limit is not None and len(value) > limit else None)
    if isinstance(value, (set, frozenset)):
        return (type(value).__name__, len(value), tuple(sorted(repr(v) for v in itertools.islice(value, limit))),
                id(value) if limit is not None and len(value) > limit else None)
    return (type(value).__qualname__, repr(value))


@dataclass(frozen=True)
class Evidence:
    score: float
    reason: str


@dataclass(frozen=True)
class Fit:
    """A prospective interaction, whose score defines contextual proximity.

    Proximity is relative to this parameter/function/context, not a physical or
    metric distance attached permanently to the candidate object.
    """
    value: Any
    parameter: str
    function: Any
    context: dict
    route: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.context, _ObservedContext):
            object.__setattr__(self, "context", _ObservedContext(self.context))


class _ObservedContext(dict):
    """Scorer reads become implicit heap dependencies of the scored result."""
    def __init__(self, values, heap=None, *, horizon=32, definition=""):
        super().__init__(values)
        self.reads = set()
        self.enumerated = False
        self.heap, self.horizon, self.definition = heap, horizon, definition
        self.objects, self.typed_queries = set(), []

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.reads.add(key)
        return super().__contains__(key)

    def __iter__(self):
        self.enumerated = True
        self.reads.update(super().keys())
        return super().__iter__()

    def items(self):
        self.enumerated = True
        self.reads.update(super().keys())
        return super().items()

    def values(self):
        self.enumerated = True
        self.reads.update(super().keys())
        return super().values()

    def keys(self):
        self.enumerated = True
        self.reads.update(super().keys())
        return super().keys()

    def copy(self):
        self.enumerated = True
        self.reads.update(super().keys())
        return dict(super().items())

    def find(self, annotation, default=None):
        """Find a typed object in lexical context, then the reachable medium.

        Binding names remain evidence elsewhere; a scorer need not hard-wire
        their spelling. Fallback heap lookup has the same bounded horizon as
        parameter binding. Presence, absence and chosen objects are tracked so
        a newly derived contextual object can reshape a previous interaction.
        """
        self.enumerated = True
        self.reads.update(super().keys())
        matches = []
        for value in super().values():
            if compatible(value, annotation) and not any(value is prior for prior in matches):
                matches.append(value)
        if not matches and self.heap is not None:
            name = getattr(annotation, "__name__", "context").lower()
            indices, _ = self.heap.nearby(annotation, name, self.definition, limit=self.horizon)
            signature = tuple(sorted((index, self.heap.nodes[index].revision) for index in indices))
            self.typed_queries.append((annotation, name, self.definition, self.horizon, signature))
            for index in indices:
                value = self.heap.nodes[index].value
                if compatible(value, annotation):
                    self.objects.add(index)
                    if not any(value is prior for prior in matches):
                        matches.append(value)
        if len(matches) > 1:
            raise Ambiguous(f"Multiple distinct context objects match {annotation}; narrow the supplied scope")
        return matches[0] if matches else default


@dataclass(frozen=True)
class Example:
    target: Any
    inputs: dict
    output: Any


@dataclass
class Function:
    call: Any
    hints: dict
    parameters: tuple
    uses: dict

    @property
    def key(self):
        return self.call.__module__ + "." + self.call.__qualname__

    @property
    def name(self):
        return self.call.__name__


@dataclass
class Candidate:
    value: Any
    score: float
    route: tuple[str, ...]
    evidence: tuple[str, ...]
    node: int
    revision: int = 0


@dataclass
class Search:
    candidates: list[Candidate]
    events: list[dict]
    heap: Heap
    complete: bool
    horizon: int = 32

    @property
    def nodes(self):
        return self.heap.nodes

    def choose(self, tolerance=1e-9):
        if any(not self.nodes[c.node].active or self.nodes[c.node].revision != c.revision for c in self.candidates):
            raise Missing("Search results were invalidated by a heap update; explore the current heap again")
        if not self.candidates:
            rejects = [e for e in self.events if e["kind"] == "reject"]
            detail = "; ".join(e["reason"] for e in rejects[-3:])
            if not self.complete:
                raise Exhausted("Search budget exhausted before a result. " + detail)
            if any(e["kind"] == "stall" for e in self.events):
                raise Stalled("Composition stalled: re-entry repeated a state. " + detail)
            missing = [e for e in self.events if e["kind"] == "missing"]
            raise Missing("No local composition inside the current horizon: " + "; ".join(e["reason"] for e in missing[-5:]) + ". " + detail)
        best = self.candidates[0]
        for other in self.candidates[1:]:
            if best.score - other.score > tolerance:
                break
            if fingerprint(best.value, None) != fingerprint(other.value, None):
                raise Ambiguous(f"Equal evidence for {best.route} and {other.route}; supply an example or scorer")
        return best

    def explain(self):
        def label(key):
            return key.rsplit(".", 1)[-1]
        return {
            "complete": self.complete,
            "scope": self.heap.scope,
            "horizon": self.horizon,
            "proximity": {"interpretation": "higher scores are nearer to the requested parameter",
                          "metric_distance": False, "inherited_fraction": .15},
            "candidates": [{"value": repr(c.value), "score": round(c.score, 5),
                            "route": [label(k) for k in c.route], "evidence": list(c.evidence)}
                           for c in self.candidates],
            "events": self.events,
            "heap": self.heap.snapshot(),
        }


def describe(fn):
    hints = get_type_hints(fn)
    parameters = tuple(inspect.signature(fn).parameters.values())
    if "return" not in hints or any(p.name not in hints for p in parameters):
        raise TypeError(f"{fn.__name__} needs annotations for every parameter and its return value")
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY) for p in parameters):
        raise TypeError(f"{fn.__name__}: only named, fixed parameters are supported")
    uses = {p.name: set() for p in parameters}
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in uses:
                uses[node.value.id].add(node.attr)
    except (OSError, TypeError, IndentationError, SyntaxError):
        pass  # Dynamic functions still have type, execution and example evidence.
    return Function(fn, hints, parameters, uses)


def _combinations(pools, limit):
    """Top-k Cartesian tuples without allocating width ** arity products."""
    if not pools:
        yield ()
        return
    start = (0,) * len(pools)
    heap = [(-sum(pool[0][0] for pool in pools), start)]
    seen = {start}
    for _ in range(limit):
        if not heap:
            break
        _, indices = heapq.heappop(heap)
        yield tuple(pool[i] for pool, i in zip(pools, indices))
        for axis, pool in enumerate(pools):
            next_indices = list(indices)
            next_indices[axis] += 1
            key = tuple(next_indices)
            if next_indices[axis] < len(pool) and key not in seen:
                seen.add(key)
                heapq.heappush(heap, (-sum(p[i][0] for p, i in zip(pools, key)), key))


class Composer:
    def __init__(self, *modules, width=5, max_depth=8, max_calls=2000, horizon=32, max_seconds=None):
        self.functions = []
        self.classes = []
        self.constants = {}
        self.scorers = []
        self.preferences = {}
        self.width, self.max_depth, self.max_calls = width, max_depth, max_calls
        self.horizon = horizon
        self.max_seconds = max_seconds
        if min(width, max_depth, max_calls, horizon) < 1:
            raise ValueError("Search budgets must be positive")
        if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
            raise ValueError("Wall-time budget must be finite and positive")
        for module in modules:
            self.discover(module)

    def discover(self, module):
        """Scan a module/namespace; no decorators, provider lists or factories."""
        namespace = vars(module)
        owner = namespace.get("__name__")
        known = {f.call for f in self.functions}
        for name, value in sorted(namespace.items()):
            if name.startswith("_"):
                continue
            if inspect.isfunction(value) and (owner is None or value.__module__ == owner):
                if value in known:
                    continue
                function = describe(value)
                if function.hints["return"] is Evidence:
                    if len(function.parameters) != 1 or function.hints[function.parameters[0].name] is not Fit:
                        raise TypeError("Scorers must have signature (Fit) -> Evidence")
                    self.scorers.append(value)
                else:
                    self.functions.append(function)
                known.add(value)
            elif inspect.isclass(value) and is_dataclass(value) and (owner is None or value.__module__ == owner):
                if value not in self.classes:
                    self.classes.append(value)
            elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                self.constants[name.lower()] = value
        return self

    def _functions(self, target, heap=None):
        functions = list(self.functions)
        goal = None
        classes = list(self.classes)
        if inspect.isclass(target) and is_dataclass(target) and target not in classes:
            classes.append(target)
        # Automatically construct data objects whose type has no computational
        # provider. Do not bypass a producer's invariants with a raw constructor.
        for cls in classes:
            if heap is not None and heap.nearby(cls, cls.__name__, cls.__module__, limit=1)[0]:
                continue
            if not any(type_provides(f.hints["return"], cls) for f in functions):
                functions.append(Function(cls, get_type_hints(cls) | {"return": cls},
                                          tuple(inspect.signature(cls).parameters.values()), {}))
        if inspect.isfunction(target):
            goal = target
            if not any(f.call is target for f in functions):
                functions.append(describe(target))
            wanted = get_type_hints(target)["return"]
        else:
            wanted = target
        # Backward type closure removes irrelevant operations, without selecting
        # a route. Cycles remain in the relevant subgraph.
        relevant = [f for f in functions if f.call is goal] if goal else []
        needed = [f.hints[p.name] for f in relevant for p in f.parameters] if goal else [wanted]
        changed = True
        while changed:
            changed = False
            for f in functions:
                supplies = type_fits if inspect.isclass(f.call) else type_provides
                if f not in relevant and any(supplies(f.hints["return"], t) for t in needed):
                    relevant.append(f)
                    needed.extend(f.hints[p.name] for p in f.parameters)
                    changed = True
        return relevant, wanted, goal

    def explore(self, target, context=None, *, heap=None, rank=None, stop=None, focus=None):
        """Enumerate bounded alternatives. stop(value) makes search lazy at a goal.

        rank is an optional result score; argument scorers are discovered from
        the same modules as providers. No global best-first claim is made.
        """
        started = time.monotonic()
        heap = heap if heap is not None else Heap()
        event_start = len(heap.events)
        for name, value in (dict(self.constants) | dict(context or {})).items():
            heap.provide(name, value)
        heap.refresh_scoring_context()
        if focus is not None:
            heap.move(focus)
        context = heap.context()
        functions, wanted, goal = self._functions(target, heap)
        nodes, events, candidates = heap.nodes, heap.events, []
        seen_calls, seen_nodes, defaults = heap.calls, {}, heap.defaults
        scored, neighborhoods, value_keys = {}, {}, {}
        projection_counts = {}
        projection_limit = self.horizon * max(2, min(self.max_depth, 8))
        collection_limited = False
        candidate_nodes = set()
        activated_context = set()
        function_ids = {(f.key, id(f.call)) for f in functions}
        near_result_types = tuple(goal_hint for f in functions
            if (f.call is goal if goal else type_fits(f.hints["return"], wanted))
            for p in f.parameters for goal_hint in (f.hints[p.name],))

        def project(annotation, name, definition):
            nonlocal collection_limited
            if annotation in (Any, object):
                return ()
            spent = projection_counts.get(annotation, 0)
            if spent >= projection_limit:
                collection_limited = True
                return ()
            new = heap.project_near(annotation, name, definition,
                                    limit=min(self.horizon, max(1, self.width), projection_limit-spent))
            projection_counts[annotation] = spent + len(new)
            return new

        def state_key(index):
            key = (index, nodes[index].revision)
            if key not in value_keys:
                value_keys[key] = fingerprint(nodes[index].value, self.horizon)
            return value_keys[key]

        def contextual_fit(index, function, parameter):
            total, reasons, dependencies, names, enumerated, queries = 0., [], set(), set(), False, []
            node = nodes[index]
            for scorer in self.scorers:
                score_key = (id(scorer), index, function.key, parameter.name)
                if score_key not in scored or heap.queries_changed(scored[score_key][4]):
                    observed = _ObservedContext(context, heap, horizon=self.horizon, definition=function.key.rsplit(".", 1)[0])
                    evidence = scorer(Fit(node.value, parameter.name, function.call, observed, node.route))
                    expanded = False
                    for annotation, name, definition, horizon, signature in tuple(observed.typed_queries):
                        if signature:
                            continue
                        expanded |= bool(project(annotation, name, definition))
                        if annotation not in activated_context and annotation not in (Any, object):
                            activated_context.add(annotation)
                            # A scorer's optional lookup can request authored
                            # computations, not manufacture arbitrary contexts
                            # from an incidental scalar field constructor.
                            if any(type_provides(f.hints["return"], annotation) for f in self.functions):
                                providers, _, _ = self._functions(annotation, heap)
                                added_providers = [f for f in providers if (f.key, id(f.call)) not in function_ids]
                                functions.extend(added_providers)
                                function_ids.update((f.key, id(f.call)) for f in added_providers)
                                if added_providers:
                                    events.append({"kind": "context_request", "type": str(annotation),
                                                   "providers": [f.name for f in added_providers],
                                                   "requested_by": function.name, "parameter": parameter.name})
                    if expanded:
                        observed = _ObservedContext(context, heap, horizon=self.horizon, definition=function.key.rsplit(".", 1)[0])
                        evidence = scorer(Fit(node.value, parameter.name, function.call, observed, node.route))
                    scored[score_key] = evidence, observed.reads, observed.enumerated, observed.objects, tuple(observed.typed_queries)
                evidence, reads, whole, objects, typed_queries = scored[score_key]
                dependencies.update(heap.bindings[name].index for name in reads if name in heap.bindings and nodes[heap.bindings[name].index].active)
                dependencies.update(objects)
                queries.extend(typed_queries)
                names.update(reads)
                enumerated |= whole
                if not math.isfinite(evidence.score):
                    raise ValueError("Scorers must return finite scores")
                total += evidence.score
                reasons.append(evidence.reason + f":{evidence.score:+g}")
            return total, reasons, tuple(sorted(dependencies)), tuple(sorted(names, key=repr)), enumerated, tuple(dict.fromkeys(queries))

        def neighborhood(function, parameter, options, excluded, selected, frontier, horizon):
            """Record a changed relational neighborhood, not every scan wave."""
            admitted = {option[1] for option in options}
            beam = {option[1] for option in selected}
            candidates = []
            for option in sorted(options + excluded, key=lambda item: (-item[0], item[1])):
                score, index, reasons, dependencies, direct, inherited, reads, enumerated, queries = option
                candidates.append({"object": index, "revision": nodes[index].revision,
                                   "name": nodes[index].name,
                                   "proximity": round(score, 8), "direct": round(direct, 8),
                                   "inherited": round(inherited, 8), "evidence": list(reasons),
                                   "admitted": index in admitted, "beam": index in beam,
                                   "admission": "ranked" if index in admitted else "definition default has stronger direct evidence",
                                   "frontier": index == frontier,
                                   "context": [{"object": i, "revision": nodes[i].revision} for i in dependencies],
                                   "read_context": list(reads), "enumerates_context": enumerated,
                                   "medium_queries": [{"type": str(query[0]), "horizon": query[3],
                                                       "objects": [ref[0] for ref in query[4]]} for query in queries]})
            signature = (function.key, parameter.name, tuple(
                (item["object"], item["revision"], item["proximity"], tuple(item["evidence"]),
                 item["admitted"], item["beam"], item["frontier"],
                 tuple((ref["object"], ref["revision"]) for ref in item["context"]),
                 tuple(item["read_context"]), item["enumerates_context"],
                 tuple((query["type"], tuple(query["objects"])) for query in item["medium_queries"])) for item in candidates),
                         horizon["matching_population"])
            if signature not in neighborhoods:
                event_id = len(events)
                neighborhoods[signature] = event_id
                events.append({"kind": "neighborhood", "event": event_id,
                               "function": function.name, "definition": function.key,
                               "parameter": parameter.name, "type": str(function.hints[parameter.name]),
                               "candidates": candidates, "scope": heap.scope, **horizon})
            return neighborhoods[signature]

        def finish(complete):
            heap.refresh_scoring_context()
            candidates[:] = [candidate for candidate in candidates if nodes[candidate.node].active
                              and nodes[candidate.node].revision == candidate.revision]
            candidates.sort(key=lambda c: (-c.score, c.route))
            if any(projection_counts.values()):
                summary = {"kind": "projection_horizon", "per_type_limit": projection_limit,
                           "projected": {str(kind): count for kind, count in projection_counts.items() if count},
                           "deferred_sources": len(heap.deferred)}
                events.insert(len(events)-1 if events and events[-1]["kind"] == "stop" else len(events), summary)
            return Search(candidates, events[event_start:], heap, complete and not collection_limited, self.horizon)
        def timed_out():
            if self.max_seconds is not None and time.monotonic()-started >= self.max_seconds:
                events.append({"kind": "budget", "reason": "wall-time budget reached",
                               "seconds": self.max_seconds})
                return True
            return False
        def projected_goal(indices):
            if goal:
                return False
            for index in indices:
                node = nodes[index]
                if index not in candidate_nodes and compatible(node.value, wanted):
                    quality = rank(node.value) if rank else 0.
                    candidates.append(Candidate(node.value, node.score+quality, node.route, node.evidence, index, node.revision))
                    candidate_nodes.add(index)
                    if stop and stop(node.value):
                        events.append({"kind": "stop", "reason": "projected object satisfies requested type", "object": index})
                        return True
            return False
        initial = project(wanted, getattr(wanted, "__name__", "result"), "") if not goal else ()
        if projected_goal(initial):
            return finish(False)
        if goal:
            goal_key = goal.__module__ + "." + goal.__qualname__
            existing = tuple(itertools.islice(reversed(heap.by_producer.get(goal_key, {})), self.horizon))
        else:
            existing, _ = heap.nearby(wanted, getattr(wanted, "__name__", "result"), "", limit=self.horizon)
        for i in existing:
            node = nodes[i]
            is_goal = node.producer == (goal.__module__ + "." + goal.__qualname__) if goal else compatible(node.value, wanted)
            if node.active and is_goal:
                candidates.append(Candidate(node.value, node.score + (rank(node.value) if rank else 0),
                                            node.route, node.evidence, i, node.revision))
                candidate_nodes.add(i)
                events.append({"kind": "reuse", "object": i, "reason": "existing goal"})
                if stop and stop(node.value):
                    events.append({"kind": "stop", "reason": "existing heap object satisfies goal predicate"})
                    return finish(False)
        calls, complete, depth_limited = 0, True, False
        for wave in range(1, self.max_calls + 2):
            added = 0
            calls_before = calls
            if not goal:
                projected = project(wanted, getattr(wanted, "__name__", "result"), "")
                added += len(projected)
                if projected_goal(projected):
                    return finish(False)
            for f in functions:
                if timed_out():
                    return finish(False)
                heap.refresh_scoring_context()
                if inspect.isclass(f.call) and (heap.nearby(f.call, f.name, f.call.__module__, limit=1)[0] or heap.can_project(f.call)):
                    continue
                pools = []
                all_pools = []
                parameter_neighborhoods = {}
                interaction_reads, interaction_enumerated = set(), False
                interaction_queries = []
                for p in f.parameters:
                    options, excluded = [], []
                    projected = project(f.hints[p.name], p.name, f.key.rsplit(".", 1)[0])
                    added += len(projected)
                    if projected_goal(projected):
                        return finish(False)
                    nearby, query = heap.nearby(f.hints[p.name], p.name, f.key.rsplit(".", 1)[0], limit=self.horizon)
                    for i in nearby:
                        node = nodes[i]
                        if node.producer.startswith("@default:"):
                            continue
                        if compatible(node.value, f.hints[p.name]):
                            reasons = ["type:+1"]
                            score = 1.0
                            overlap = terms(node.name) & terms(p.name)
                            if node.name.lower() == p.name.lower():
                                score += 1
                                reasons.append("name:+1")
                            elif overlap:
                                score += .2 * len(overlap)
                                reasons.append(f"name-overlap:+{.2 * len(overlap):g}")
                            if node.route and node.route[-1].rsplit(".", 1)[0] == f.key.rsplit(".", 1)[0]:
                                score += .1
                                reasons.append("locality:+0.1")
                            for attr in f.uses.get(p.name, ()):
                                if hasattr(node.value, attr):
                                    score += .1
                                    reasons.append(f"body-uses-{attr}:+0.1")
                                else:
                                    score -= 1
                                    reasons.append(f"body-missing-{attr}:-1")
                            contextual, reasons_fit, scoring_dependencies, reads, enumerated, queries = contextual_fit(i, f, p)
                            score += contextual
                            reasons.extend(reasons_fit)
                            inherited = node.score * .15
                            reasons.append(f"inherited-proximity:{inherited:+g}")
                            option = (score + inherited, i, tuple(reasons), scoring_dependencies, score, inherited, reads, enumerated, queries)
                            # A primitive default is direct definition evidence.
                            # Unrelated scalar fields must not override it on the
                            # strength of their parent's route score alone.
                            if p.default is not p.empty and isinstance(node.value, (str, int, float, bool)) and score < 1.5:
                                excluded.append(option)
                                continue
                            options.append(option)
                    if p.default is not p.empty:
                        # A default is evidence, not mandatory wiring.
                        default_key = (f.key, p.name)
                        if default_key not in defaults:
                            defaults[default_key] = heap.add(p.name, p.default, producer="@default:" + f.key).index
                        index = defaults[default_key]
                        contextual, reasons_fit, dependencies, reads, enumerated, queries = contextual_fit(index, f, p)
                        options.append((1.5 + contextual, index, ("default:+1.5",) + tuple(reasons_fit), dependencies,
                                        1.5 + contextual, 0.0, reads, enumerated, queries))
                    interaction_reads.update(name for option in options + excluded for name in option[6])
                    interaction_enumerated |= any(option[7] for option in options + excluded)
                    interaction_queries.extend(query for option in options + excluded for query in option[8])
                    options.sort(key=lambda x: (-x[0], x[1]))
                    selected = options[:self.width]
                    reserved = None
                    # Reserve one beam slot for the frontier: old, high-scoring
                    # states must not starve productive recurrence indefinitely.
                    if options:
                        frontier = max(options, key=lambda x: nodes[x[1]].depth)
                        if frontier not in selected:
                            selected[-1] = frontier
                            reserved = frontier[1]
                    pools.append(selected)
                    all_pools.append(options)
                    parameter_neighborhoods[p.name] = neighborhood(f, p, options, excluded, selected, reserved, query)
                    if not options:
                        event = {"kind": "missing", "function": f.name,
                                 "reason": f"{f.name}.{p.name}: {f.hints[p.name]}"}
                        if event not in events:
                            events.append(event)
                if any(not pool for pool in pools):
                    continue
                # Enumerate and rank the Cartesian beam, rather than taking its
                # lexicographic prefix (which would starve later arguments).
                fresh_calls, memoized = 0, 0
                preferred = _combinations(pools, self.width ** 2)
                def remaining():
                    # Once a local goal already exists, unchosen argument
                    # combinations stay outside its beam unless an explicit
                    # stopping condition asks us to keep looking. Intermediate
                    # products can still discover new, better goal neighbors.
                    result_producer = (f.call is goal if goal else type_fits(f.hints["return"], wanted)) or any(
                        type_provides(f.hints["return"], target_type) for target_type in near_result_types)
                    if not (result_producer and candidates and stop is None):
                        yield from _combinations(all_pools, self.horizon * max(1, len(f.parameters)) * max(1, self.width ** 2))
                proposals = itertools.chain(preferred, remaining())
                for combination in proposals:
                    if timed_out():
                        return finish(False)
                    ids = tuple(x[1] for x in combination)
                    score_ids = tuple(sorted(set(i for x in combination for i in x[3]) |
                                             {heap.bindings[name].index for name in interaction_reads
                                              if name in heap.bindings and nodes[heap.bindings[name].index].active}))
                    dependencies = tuple(dict.fromkeys(ids + score_ids))
                    typed_queries = tuple(dict.fromkeys(interaction_queries))
                    context_signature = (heap.context_signature(interaction_reads, interaction_enumerated), typed_queries)
                    key = (f.key, id(f.call), tuple((i, nodes[i].revision) for i in dependencies), context_signature)
                    if key in seen_calls:
                        memoized += 1
                        continue
                    if fresh_calls >= self.width ** 2:
                        break
                    parents = [nodes[i] for i in ids]
                    depth = 1 + max((n.depth for n in parents), default=0)
                    if depth > self.max_depth:
                        depth_limited = True
                        events.append({"kind": "budget", "reason": "derivation depth bound reached", "function": f.name})
                        continue
                    if calls >= self.max_calls:
                        complete = False
                        break
                    calls += 1
                    fresh_calls += 1
                    seen_calls.add(key)
                    arguments = {p.name: n.value for p, n in zip(f.parameters, parents)}
                    route = tuple(dict.fromkeys(k for n in parents for k in n.route)) + (f.key,)
                    reentry = any(f.key in n.route for n in parents)
                    try:
                        value = f.call(**arguments)
                        result_type = f.hints["return"]
                        # Declared collection members are checked when locally
                        # projected; validating a whole distant collection here
                        # would defeat lazy observation.
                        if element_types(result_type) and isinstance(value, (list, tuple)):
                            variants = get_args(result_type) if get_origin(result_type) in (Union, types.UnionType) else (result_type,)
                            valid = any(isinstance(value, get_origin(part)) for part in variants if get_origin(part) in (list, tuple))
                        else:
                            valid = compatible(value, result_type)
                        if not valid:
                            raise TypeError("return value violates annotation")
                    except Exception as exc:
                        events.append({"kind": "reject", "function": f.name,
                                       "reason": f"{type(exc).__name__}: {exc}", "depth": depth})
                        continue
                    value_key = fingerprint(value, self.horizon)
                    ancestors, pending = set(), list(dependencies)
                    while pending:
                        i = pending.pop()
                        if i not in ancestors:
                            ancestors.add(i)
                            pending.extend(nodes[i].parents)
                    repeated = any(type(nodes[i].value) is type(value) and state_key(i) == value_key for i in ancestors)
                    is_goal = (f.call is goal if goal else compatible(value, wanted))
                    situation = (f.key, value_key, tuple((p.name, state_key(i)) for p, i in zip(f.parameters, ids)), context_signature, heap.epoch)
                    seen_situation = situation in heap.situations
                    heap.situations.add(situation)
                    if repeated and seen_situation and not is_goal:
                        reused = next((i for i in ids if nodes[i].value is value), None)
                        if reused is not None:
                            heap.reuse(Handle(heap.scope, reused))
                        events.append({"kind": "stall", "function": f.name, "depth": depth,
                                       "reason": "unchanged or previously visited ancestor state"})
                        continue
                    if reentry:
                        events.append({"kind": "reenter", "function": f.name, "depth": depth,
                                       "state": preview(value, 240)})
                    if repeated and not seen_situation and not is_goal:
                        events.append({"kind": "spiral", "function": f.name, "depth": depth,
                                       "reason": "similar output reached under a new complete interaction situation"})
                    input_proximity = sum(x[0] for x in combination) / max(1, len(combination))
                    score = input_proximity
                    credit = self.preferences.get(f.key, 0)
                    # Earlier interaction costs already travel with inherited
                    # proximity. Charge this interaction once; recharging the
                    # whole ancestry makes evidence depend on recurrence length.
                    interaction_cost = -.02
                    score += credit + interaction_cost
                    evidence = tuple(r for x in combination for r in x[2]) + (f"examples:{credit:+g}",)
                    identity = (f.key, value_key)
                    # A changed scoring context can invalidate a previously
                    # derived value. That expired product must not permanently
                    # occupy the local output beam and prevent reconstruction.
                    previous = seen_nodes.setdefault(identity, [])
                    if sum(nodes[i].active for i in previous) >= self.width:
                        continue
                    index = heap.add(f.name, value, score=score, route=route, depth=depth,
                                     parents=dependencies, evidence=evidence, producer=f.key,
                                     annotation=f.hints["return"]).index
                    previous.append(index)
                    heap.record_scoring_context(index, interaction_reads, interaction_enumerated, typed_queries)
                    events.append({"kind": "apply", "function": f.name, "output": index,
                                   "arguments": {p.name: i for p, i in zip(f.parameters, ids)},
                                   "score_dependencies": list(score_ids),
                                   "score": round(score, 5), "depth": depth, "reentry": reentry,
                                   "parameter_neighborhoods": parameter_neighborhoods,
                                   "memoized_proposals_skipped": memoized,
                                   "locality": {"input_proximity": round(input_proximity, 8),
                                                "function_preference": credit, "interaction_cost": interaction_cost,
                                                "product_proximity": round(score, 8)},
                                   "evidence": list(evidence)})
                    added += 1
                    if is_goal:
                        quality = rank(value) if rank else 0.0
                        if not math.isfinite(quality):
                            raise ValueError("Result score must be finite")
                        candidates.append(Candidate(value, score + quality, route, evidence + (f"result:{quality:+g}",), index))
                        candidate_nodes.add(index)
                        if stop and stop(value):
                            events.append({"kind": "stop", "reason": "goal predicate satisfied", "depth": depth})
                            return finish(False)
                    if projected_goal(project(wanted, getattr(wanted, "__name__", "result"), "") if not goal else ()):
                        return finish(False)
                if not complete:
                    break
            if not complete or (not added and calls == calls_before):
                break
        else:
            complete = False
            events.append({"kind": "budget", "reason": "interaction wave bound reached"})
        return finish(complete and not depth_limited)

    def solve(self, target, context=None, **kwargs):
        return self.explore(target, context, **kwargs).choose().value

    def learn(self, examples):
        """Replay executable examples; successful ancestry earns route credit.

        Keep the best credit for each function per example to avoid rewarding
        redundant routes. Examples shape future search, not an answer lookup.
        """
        report = []
        for example in examples:
            search = self.explore(example.target, example.inputs)
            credits = {}
            successes = 0
            for candidate in search.candidates:
                exact = fingerprint(candidate.value, None) == fingerprint(example.output, None)
                if isinstance(candidate.value, str) and isinstance(example.output, str):
                    similarity = SequenceMatcher(None, candidate.value, example.output).ratio()
                else:
                    similarity = float(exact)
                reward = 2 * similarity - 1
                if reward > 0:
                    reward /= max(1, len(set(candidate.route)))
                successes += exact
                for key in set(candidate.route):
                    credits[key] = max(credits.get(key, -1), reward)
            for key, credit in credits.items():
                self.preferences[key] = self.preferences.get(key, 0) + credit
            report.append({"candidates": len(search.candidates), "exact": successes, "credit": credits})
        return report
