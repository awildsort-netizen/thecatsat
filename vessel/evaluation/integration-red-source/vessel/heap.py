"""The scoped execution medium: objects, versions, bindings and derivations.

Handles have heap-local identity. Updates retain a handle and invalidate every
derived descendant. Functions add immutable versions; explicit updates happen
between evaluations. No session objects live in the composer or a global cache.
"""
from dataclasses import dataclass, fields, is_dataclass
from collections import deque
import itertools
import types
from typing import Any, Union, get_args, get_origin
from uuid import uuid4


@dataclass(frozen=True)
class Handle:
    scope: str
    index: int


@dataclass
class Node:
    value: Any
    name: str
    score: float = 0
    route: tuple[str, ...] = ()
    depth: int = 0
    parents: tuple[int, ...] = ()
    evidence: tuple[str, ...] = ()
    producer: str = ""
    revision: int = 0
    active: bool = True


class Heap:
    def __init__(self):
        self.scope = uuid4().hex
        self.nodes: list[Node] = []
        self.bindings: dict[str, Handle] = {}
        self.events: list[dict] = []
        self.calls = set()
        self.defaults = {}
        self.active = {}
        self.by_type, self.by_name, self.by_definition, self.by_producer, self.by_identity = {}, {}, {}, {}, {}
        self.children = {}
        self.focus = None
        self.trajectory = []
        self.scoring_context = {}
        self.situations = set()
        self.epoch = 0

    def _index(self, index):
        node = self.nodes[index]
        self.active[index] = None
        for table, key in ((self.by_type, type(node.value)), (self.by_name, node.name.lower()),
                           (self.by_definition, node.producer.rsplit(".", 1)[0]), (self.by_producer, node.producer)):
            table.setdefault(key, {})[index] = None
        if not isinstance(node.value, (str, int, float, bool, type(None))):
            self.by_identity.setdefault(id(node.value), {})[index] = None

    def _unindex(self, index):
        node = self.nodes[index]
        self.active.pop(index, None)
        for table, key in ((self.by_type, type(node.value)), (self.by_name, node.name.lower()),
                           (self.by_definition, node.producer.rsplit(".", 1)[0]), (self.by_producer, node.producer)):
            table.get(key, {}).pop(index, None)
        self.by_identity.get(id(node.value), {}).pop(index, None)

    def move(self, handle, *, reason="explicit focus"):
        self._node(handle)
        if self.focus != handle:
            previous = self.focus.index if self.focus is not None else None
            self.focus = handle
            self.trajectory.append(handle.index)
            self.events.append({"kind": "move", "from": previous, "to": handle.index, "reason": reason})

    def _type_buckets(self, annotation):
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            return tuple(dict.fromkeys(t for part in get_args(annotation) for t in self._type_buckets(part)))
        if annotation is Any or annotation is object:
            return tuple(self.by_type)
        target = origin or (type(None) if annotation is None else annotation)
        result = []
        for actual in self.by_type:
            try:
                if issubclass(actual, target):
                    result.append(actual)
            except TypeError:
                pass
        return tuple(result)

    def nearby(self, annotation, name, definition, *, limit=32, focus=None):
        """A bounded indexed horizon, before structural and contextual scoring.

        Ordered indexes avoid examining every matching object. Name, causal,
        definition and typed-recency streams each get a share of the horizon.
        This is a retrieval heuristic, not a metric or completeness guarantee.
        """
        buckets = self._type_buckets(annotation)
        allowed = set(buckets)
        population = sum(len(self.by_type[t]) for t in buckets)
        position = focus or self.focus
        touched = set()
        def eligible(indices, budget):
            for index in itertools.islice(indices, budget):
                touched.add(index)
                node = self.nodes[index]
                if node.active and type(node.value) in allowed and not node.producer.startswith("@default:"):
                    yield index
        def causal():
            if position is None:
                return
            pending, visited = deque([position.index]), set()
            while pending and len(visited) < limit * 4:
                index = pending.popleft()
                if index in visited:
                    continue
                visited.add(index)
                yield index
                room = max(0, limit * 4 - len(pending))
                pending.extend(itertools.islice(self.nodes[index].parents, room))
                room = max(0, limit * 4 - len(pending))
                pending.extend(itertools.islice(reversed(self.children.get(index, {})), room))
        def typed():
            streams = [iter(reversed(self.by_type[t])) for t in buckets]
            for _ in range(limit * 4):
                alive = []
                for stream in streams:
                    index = next(stream, None)
                    if index is not None:
                        alive.append(stream)
                        yield index
                streams = alive
                if not streams:
                    break
        streams = [iter(eligible(reversed(self.by_name.get(name.lower(), {})), limit * 4)),
                   iter(eligible(causal(), limit * 4)),
                   iter(eligible(reversed(self.by_definition.get(definition, {})), limit * 4)),
                   iter(eligible(typed(), limit * 4))]
        result, seen = [], set()
        while streams and len(result) < limit:
            alive = []
            for stream in streams:
                index = next(stream, None)
                if index is not None:
                    alive.append(stream)
                    if index not in seen:
                        seen.add(index)
                        result.append(index)
                        if len(result) == limit:
                            break
            streams = alive
        return tuple(result), {"horizon": limit, "screened": len(touched), "queried": len(result),
                               "matching_population": population, "deferred": max(0, population-len(result)),
                               "position": position.index if position is not None else None}

    def context_signature(self, names, enumerated=False):
        references = []
        for name in sorted(names, key=repr):
            handle = self.bindings.get(name)
            reference = (handle.index, self.nodes[handle.index].revision) if handle is not None and self.nodes[handle.index].active else None
            references.append((name, reference))
        keys = tuple(sorted(self.context(), key=repr)) if enumerated else None
        return tuple(references), keys

    def typed_signature(self, annotation, name, definition, limit):
        indices, _ = self.nearby(annotation, name, definition, limit=limit)
        return tuple(sorted((index, self.nodes[index].revision) for index in indices))

    def queries_changed(self, queries):
        return any(self.typed_signature(annotation, name, definition, limit) != signature
                   for annotation, name, definition, limit, signature in queries)

    def record_scoring_context(self, index, names, enumerated=False, queries=()):
        if names or enumerated or queries:
            self.scoring_context[index] = (frozenset(names), enumerated, self.context_signature(names, enumerated), tuple(queries))

    def invalidate(self, indices, *, reason):
        pending, invalid = deque(indices), set()
        while pending:
            index = pending.popleft()
            if index in invalid or not self.nodes[index].active:
                continue
            invalid.add(index)
            self._unindex(index)
            self.nodes[index].active = False
            pending.extend(self.children.get(index, {}))
        if invalid:
            self.events.append({"kind": "invalidate", "objects": sorted(invalid), "reason": reason})
        if self.focus is not None and self.focus.index in invalid:
            previous = self.focus.index
            replacement = next(iter(reversed(self.active)), None)
            if replacement is not None:
                self.move(Handle(self.scope, replacement), reason="previous position invalidated")
            else:
                self.focus = None
                self.events.append({"kind": "move", "from": previous, "to": None, "reason": "no active position"})
        return invalid

    def refresh_scoring_context(self):
        changed = [index for index, (names, enumerated, signature, queries) in self.scoring_context.items()
                   if self.nodes[index].active and (self.context_signature(names, enumerated) != signature
                                                    or self.queries_changed(queries))]
        return self.invalidate(changed, reason="contextual proximity dependencies changed")

    def _node(self, handle):
        if not isinstance(handle, Handle) or handle.scope != self.scope:
            raise ValueError("Handle belongs to a different heap scope")
        node = self.nodes[handle.index]
        if not node.active:
            raise ValueError("Heap object was invalidated by an ancestor update")
        return node

    def get(self, handle):
        return self._node(handle).value

    def _project(self, index):
        node = self.nodes[index]
        if is_dataclass(node.value) and not isinstance(node.value, type):
            for field in fields(node.value):
                self.add(field.name, getattr(node.value, field.name), parents=(index,),
                         score=node.score, route=node.route, depth=node.depth,
                         evidence=("field:" + field.name,), producer="@field", project=False)

    def add(self, name, value, *, parents=(), score=0, route=(), depth=0,
            evidence=(), producer="", project=True):
        """Add a fresh heap slot, preserving every original input object."""
        index = len(self.nodes)
        scalar = isinstance(value, (str, int, float, bool, type(None)))
        alias = next(iter(self.by_identity.get(id(value), {})), None) if not scalar else None
        self.nodes.append(Node(value, name, score, route, depth, parents, evidence, producer))
        self._index(index)
        for parent in parents:
            self.children.setdefault(parent, {})[index] = None
        self.events.append({"kind": "add", "object": index, "name": name,
                            "parents": list(parents), "depth": depth,
                            "identity": "value" if scalar else ("alias" if alias is not None else "fresh-object"),
                            "alias_of": alias, "state": repr(value)[:160]})
        if project:
            self._project(index)
        handle = Handle(self.scope, index)
        if producer != "@field" and not producer.startswith("@default:"):
            self.move(handle, reason="new local object")
        return handle

    def reuse(self, handle, *, name=None):
        value = self.get(handle)
        if name is not None:
            self.bindings[name] = handle
        self.events.append({"kind": "reuse", "object": handle.index, "name": name})
        return value

    def update(self, handle, value):
        """Replace the value at a stable logical identity; invalidate descendants.

        This is an explicit versioned replacement, not arbitrary in-place Python
        mutation. Old derived objects remain inspectable but cannot be rebound.
        """
        node = self._node(handle)
        self.epoch += 1
        invalid = self.invalidate(self.children.get(handle.index, {}), reason="ancestor updated")
        self._unindex(handle.index)
        for parent in node.parents:
            self.children.get(parent, {}).pop(handle.index, None)
        node.value = value
        node.revision += 1
        node.score, node.route, node.depth, node.parents = 0, (), 0, ()
        node.producer, node.evidence = "", ()
        self._index(handle.index)
        self.events.append({"kind": "update", "object": handle.index, "revision": node.revision,
                            "invalidated": sorted(invalid), "epoch": self.epoch, "state": repr(value)[:160]})
        self._project(handle.index)
        self.move(handle, reason="updated local object")
        return handle

    def provide(self, name, value):
        """Bind input by name, reusing identity or explicitly replacing its slot."""
        handle = self.bindings.get(name)
        if handle is not None and self.nodes[handle.index].active:
            if self.get(handle) is value:
                self.reuse(handle, name=name)
            else:
                self.update(handle, value)
            return handle
        if not isinstance(value, (str, int, float, bool, type(None))):
            index = next(iter(self.by_identity.get(id(value), {})), None)
            if index is not None:
                handle = Handle(self.scope, index)
                self.reuse(handle, name=name)
                return handle
        handle = self.add(name, value)
        self.bindings[name] = handle
        return handle

    def context(self):
        return {name: self.get(handle) for name, handle in self.bindings.items()
                if self.nodes[handle.index].active}

    def snapshot(self):
        return [{"object": i, "name": n.name, "revision": n.revision, "active": n.active,
                 "type": type(n.value).__qualname__, "parents": list(n.parents),
                 "depth": n.depth, "score": round(n.score, 5), "value": repr(n.value)[:240]}
                for i, n in enumerate(self.nodes)]
