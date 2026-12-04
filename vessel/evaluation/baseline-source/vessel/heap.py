"""The scoped execution medium: objects, versions, bindings and derivations.

Handles have heap-local identity. Updates retain a handle and invalidate every
derived descendant. Functions add immutable versions; explicit updates happen
between evaluations. No session objects live in the composer or a global cache.
"""
from dataclasses import dataclass, fields, is_dataclass
from typing import Any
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
        alias = next((i for i, n in enumerate(self.nodes) if n.active and n.value is value), None) if not scalar else None
        self.nodes.append(Node(value, name, score, route, depth, parents, evidence, producer))
        self.events.append({"kind": "add", "object": index, "name": name,
                            "parents": list(parents), "depth": depth,
                            "identity": "value" if scalar else ("alias" if alias is not None else "fresh-object"),
                            "alias_of": alias, "state": repr(value)[:160]})
        if project:
            self._project(index)
        return Handle(self.scope, index)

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
        invalid = {handle.index}
        for i, descendant in enumerate(self.nodes):
            if i != handle.index and descendant.active and any(p in invalid for p in descendant.parents):
                descendant.active = False
                invalid.add(i)
        node.value = value
        node.revision += 1
        node.score, node.route, node.depth, node.parents = 0, (), 0, ()
        node.producer, node.evidence = "", ()
        self.events.append({"kind": "update", "object": handle.index, "revision": node.revision,
                            "invalidated": sorted(invalid - {handle.index}), "state": repr(value)[:160]})
        self._project(handle.index)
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
            for i, node in enumerate(self.nodes):
                if node.active and node.value is value:
                    handle = Handle(self.scope, i)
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
