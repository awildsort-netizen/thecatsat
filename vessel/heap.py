"""The scoped execution medium: objects, versions, bindings and derivations.

Handles have heap-local identity. Updates retain a handle and invalidate every
derived descendant. Functions add immutable versions; explicit updates happen
between evaluations. No session objects live in the composer or a global cache.
"""
from dataclasses import dataclass, fields, is_dataclass
from collections import deque
import itertools
import types
from typing import Any, Union, get_args, get_origin, get_type_hints
from functools import lru_cache
from uuid import uuid4


@lru_cache(maxsize=1024)
def _field_types(cls):
    try:
        return get_type_hints(cls)
    except (TypeError, NameError):
        return {field.name: field.type for field in fields(cls)}


def element_types(annotation):
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        return tuple(t for part in args for t in element_types(part))
    if origin in (list, tuple):
        return tuple(t for t in args if t is not Ellipsis)
    return ()


@lru_cache(maxsize=2048)
def provided_types(annotation):
    """Bounded structural affordances, without inspecting any object values."""
    result, visited = [], set()
    def visit(current, depth):
        if current in (Any, object) or (depth and current is type(None)) or isinstance(current, str) or current in visited or depth > 4:
            return
        visited.add(current)
        origin = get_origin(current)
        if origin in (Union, types.UnionType):
            # Direct optional results can provide absence. A nested nullable
            # field is not a reason to open an unrelated structure merely to
            # satisfy some other optional role with None.
            if not depth:
                result.append(current)
            for part in get_args(current):
                visit(part, depth+1)
            return
        result.append(current)
        for member in element_types(current):
            visit(member, depth+1)
        if isinstance(current, type) and is_dataclass(current):
            for member in _field_types(current).values():
                visit(member, depth+1)
    visit(annotation, 0)
    return tuple(result)


def _fits(produced, wanted):
    if produced == wanted:
        return True
    if get_origin(wanted) in (Union, types.UnionType):
        return any(_fits(produced, part) for part in get_args(wanted))
    if get_origin(produced) in (Union, types.UnionType):
        return any(_fits(part, wanted) for part in get_args(produced))
    try:
        return issubclass(get_origin(produced) or produced, get_origin(wanted) or wanted)
    except TypeError:
        return False


def preview(value, limit=160, depth=2):
    """Trace an observation without rendering unvisited collection contents."""
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return f"{type(value).__name__}(length={len(value)}, members=deferred)"
    if is_dataclass(value) and not isinstance(value, type):
        if depth <= 0:
            return type(value).__qualname__ + "(...)"
        parts = (field.name + "=" + preview(getattr(value, field.name), limit, depth-1) for field in fields(value)[:8])
        return (type(value).__qualname__ + "(" + ", ".join(parts) + ")")[:limit]
    if isinstance(value, (str, bytes)):
        return (repr(value[:limit]) + ("..." if len(value) > limit else ""))[:limit]
    return repr(value)[:limit]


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
    annotation: Any = None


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
        self.deferred = {}
        self.deferred_by_type = {}
        self.type_versions = {}
        self.type_schema = 0
        self._bucket_cache, self._typed_cache = {}, {}
        self._scoring_queries = set()
        self._refresh_token = None

    def _defer(self, index, *, record=False):
        node = self.nodes[index]
        members = element_types(node.annotation)
        if isinstance(node.value, (list, tuple)) and members:
            available = tuple(t for member in members for t in provided_types(member))
            kind = "elements"
        elif record and is_dataclass(node.value) and not isinstance(node.value, type):
            available = tuple(t for member in _field_types(type(node.value)).values() for t in provided_types(member))
            kind = "fields"
        else:
            return
        self.deferred[index] = {"kind": kind, "cursor": 0, "done": set()}
        for annotation in available:
            key = get_origin(annotation) or annotation
            if isinstance(key, type):
                self.deferred_by_type.setdefault(key, {})[index] = None

    def _undefer(self, index):
        self.deferred.pop(index, None)
        for sources in self.deferred_by_type.values():
            sources.pop(index, None)

    def project_near(self, annotation, name, definition, *, limit=8):
        """Expose one finite page of requested typed affordances, never Any."""
        if annotation in (Any, object) or limit <= 0:
            return ()
        available = [sources for kind, sources in self.deferred_by_type.items() if _fits(kind, annotation)]
        streams = [iter(reversed(sources)) for sources in available]
        sources, seen = [], set()
        # Favor causal sources around the current position, then indexed recency.
        if self.focus is not None:
            local = (self.focus.index,) + self.nodes[self.focus.index].parents
            local += tuple(itertools.islice(reversed(self.children.get(self.focus.index, {})), limit))
            for index in local:
                if index in self.deferred and any(index in bucket for bucket in available):
                    sources.append(index)
                    seen.add(index)
        while streams and len(sources) < limit:
            alive = []
            for stream in streams:
                index = next(stream, None)
                if index is not None:
                    alive.append(stream)
                    if index not in seen:
                        sources.append(index)
                        seen.add(index)
            streams = alive
        created = []
        for index in sources[:limit]:
            if len(created) >= limit:
                break
            node, deferred = self.nodes[index], self.deferred.get(index)
            if deferred is None or not node.active:
                continue
            if deferred["kind"] == "fields":
                for field, hint in _field_types(type(node.value)).items():
                    if field in deferred["done"] or not any(_fits(t, annotation) for t in provided_types(hint)):
                        continue
                    deferred["done"].add(field)
                    child = self.add(field, getattr(node.value, field), parents=(index,), score=node.score,
                                     route=node.route, depth=node.depth, annotation=hint,
                                     evidence=("field:"+field,), producer="@field", project=False)
                    created.append(child.index)
                    self.events.append({"kind": "project", "source": index, "output": child.index,
                                        "field": field, "type": str(hint), "horizon": limit})
                    if len(created) >= limit:
                        break
                remaining = [hint for field, hint in _field_types(type(node.value)).items() if field not in deferred["done"]]
                for kind, bucket in self.deferred_by_type.items():
                    if index in bucket and not any(_fits(provided, kind) for hint in remaining for provided in provided_types(hint)):
                        bucket.pop(index, None)
                if not remaining:
                    self._undefer(index)
                continue
            hints = element_types(node.annotation)
            homogeneous = get_origin(node.annotation) is list or get_args(node.annotation)[-1:] == (Ellipsis,)
            scanned = 0
            while deferred["cursor"] < len(node.value) and scanned < limit*4 and len(created) < limit:
                offset = deferred["cursor"]
                hint = hints[0] if homogeneous else hints[min(offset, len(hints)-1)]
                deferred["cursor"] += 1
                scanned += 1
                # A local page can contain heterogeneous declared members.
                # Exposing the page preserves them for their own later roles;
                # skipping an unmatched position would lose that affordance.
                value = node.value[offset]
                child = self.add(getattr(get_origin(hint) or hint, "__name__", name).lower(), value,
                                 parents=(index,), score=node.score, route=node.route, depth=node.depth,
                                 annotation=hint, evidence=(f"element:{offset}", "declared:"+str(hint)),
                                 producer="@element")
                created.append(child.index)
                self.events.append({"kind": "project", "source": index, "output": child.index,
                                    "element": offset, "type": str(hint), "horizon": limit,
                                    "remaining": len(node.value)-deferred["cursor"]})
            if deferred["cursor"] >= len(node.value):
                self._undefer(index)
        return tuple(created)

    def can_project(self, annotation):
        if annotation in (Any, object):
            return False
        return any(bucket for kind, bucket in self.deferred_by_type.items() if _fits(kind, annotation))

    def _index(self, index):
        node = self.nodes[index]
        kind = type(node.value)
        if kind not in self.by_type:
            self.type_schema += 1
        self.type_versions[kind] = self.type_versions.get(kind, 0) + 1
        self.active[index] = None
        for table, key in ((self.by_type, type(node.value)), (self.by_name, node.name.lower()),
                           (self.by_definition, node.producer.rsplit(".", 1)[0]), (self.by_producer, node.producer)):
            table.setdefault(key, {})[index] = None
        if not isinstance(node.value, (str, int, float, bool, type(None))):
            self.by_identity.setdefault(id(node.value), {})[index] = None

    def _unindex(self, index):
        self._undefer(index)
        node = self.nodes[index]
        kind = type(node.value)
        self.type_versions[kind] = self.type_versions.get(kind, 0) + 1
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
        cached = self._bucket_cache.get(annotation)
        if cached is not None and cached[0] == self.type_schema:
            return cached[1]
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            result = tuple(dict.fromkeys(t for part in get_args(annotation) for t in self._type_buckets(part)))
            self._bucket_cache[annotation] = self.type_schema, result
            return result
        if annotation is Any or annotation is object:
            result = tuple(self.by_type)
            self._bucket_cache[annotation] = self.type_schema, result
            return result
        target = origin or (type(None) if annotation is None else annotation)
        result = []
        for actual in self.by_type:
            try:
                if issubclass(actual, target):
                    result.append(actual)
            except TypeError:
                pass
        result = tuple(result)
        self._bucket_cache[annotation] = self.type_schema, result
        return result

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
        buckets = self._type_buckets(annotation)
        population = sum(len(self.by_type[kind]) for kind in buckets)
        # If every object of this type fits inside the horizon, movement cannot
        # alter which ones are reachable. Unrelated heap additions need no scan.
        position = self.focus.index if population > limit and self.focus is not None else None
        versions = tuple((kind, self.type_versions.get(kind, 0)) for kind in buckets)
        key, token = (annotation, name, definition, limit), (versions, position)
        cached = self._typed_cache.get(key)
        if cached is not None and cached[0] == token:
            return cached[1]
        if population <= limit:
            indices = [index for kind in buckets for index in self.by_type[kind]
                       if not self.nodes[index].producer.startswith("@default:")]
        else:
            indices, _ = self.nearby(annotation, name, definition, limit=limit)
        signature = tuple(sorted((index, self.nodes[index].revision) for index in indices))
        self._typed_cache[key] = token, signature
        return signature

    def queries_changed(self, queries):
        return any(self.typed_signature(annotation, name, definition, limit) != signature
                   for annotation, name, definition, limit, signature in queries)

    def record_scoring_context(self, index, names, enumerated=False, queries=()):
        if names or enumerated or queries:
            self.scoring_context[index] = (frozenset(names), enumerated, self.context_signature(names, enumerated), tuple(queries))
            self._scoring_queries.update(query[:4] for query in queries)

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
        roots = self.context_signature(self.bindings, True)
        queried = tuple((query, self.typed_signature(*query)) for query in sorted(self._scoring_queries, key=repr))
        token = roots, queried
        if token == self._refresh_token:
            return set()
        self._refresh_token = token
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
            hints = _field_types(type(node.value))
            for field in fields(node.value):
                self.add(field.name, getattr(node.value, field.name), parents=(index,),
                         score=node.score, route=node.route, depth=node.depth,
                         evidence=("field:" + field.name,), producer="@field", project=False,
                         annotation=hints.get(field.name))

    def add(self, name, value, *, parents=(), score=0, route=(), depth=0,
            evidence=(), producer="", project=True, annotation=None):
        """Add a fresh heap slot, preserving every original input object."""
        index = len(self.nodes)
        scalar = isinstance(value, (str, int, float, bool, type(None)))
        alias = next(iter(self.by_identity.get(id(value), {})), None) if not scalar else None
        self.nodes.append(Node(value, name, score, route, depth, parents, evidence, producer, annotation=annotation))
        self._index(index)
        for parent in parents:
            self.children.setdefault(parent, {})[index] = None
        self.events.append({"kind": "add", "object": index, "name": name,
                            "parents": list(parents), "depth": depth,
                            "identity": "value" if scalar else ("alias" if alias is not None else "fresh-object"),
                            "alias_of": alias, "state": preview(value)})
        self._defer(index, record=not project)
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
                            "invalidated": sorted(invalid), "epoch": self.epoch, "state": preview(value)})
        self._defer(handle.index)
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
                 "depth": n.depth, "score": round(n.score, 5), "value": preview(n.value, 240),
                 "declared_type": str(n.annotation) if n.annotation is not None else None}
                for i, n in enumerate(self.nodes)]
