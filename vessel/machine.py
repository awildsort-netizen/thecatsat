"""A thin entry point. Conversations are heaps; behavior lives in the medium.

The machine declares no capabilities: the composer discovers them from the
modules that define whatever is on the heap — the model, the world, the
prompt. Adding material changes behavior; code wiring does not."""
from __future__ import annotations

from .compose import Budget, Missing, Trace, compose
from .heap import Heap
from .lang import Draft, Material, Prompt, Reply, Tokens
from .model import Model
from .world import World

fallback = "I have nothing nearby for that yet."


class Machine:
    def __init__(self, model: Model, roots: tuple[str, ...] = ()):
        self.model = model
        self.world = World.at(*roots) if roots else None

    def conversation(self, scope: str = "conversation") -> Heap:
        heap = Heap(scope)
        heap.add(self.model, "model")
        if self.world and self.world.roots:
            heap.add(self.world, "world")
        return heap

    def respond(self, heap: Heap, text: str,
                budget: Budget | None = None) -> tuple[str, Trace]:
        """One turn: refresh the situation, then ask the medium for a Reply."""
        previous = None
        for entity in heap.live():
            if isinstance(entity.value, Prompt):
                previous = entity
            elif isinstance(entity.value, (Reply, Draft, Tokens, Material)):
                heap.retire(entity)      # turn-local products leave the scene
        heap.advance()
        if previous is not None:
            heap.update(previous, Prompt(text))
        else:
            heap.add(Prompt(text), "prompt")
        try:
            outcome = compose(Reply, heap, credit=self.model.credit,
                              budget=budget or Budget(calls=640, patience=96))
            return outcome.value.text, outcome.trace
        except Missing as error:
            return fallback, error.trace or Trace(Reply, heap.scope)
