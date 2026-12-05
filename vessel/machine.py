"""A thin entry point. Conversations are heaps; behavior lives in the medium.

The machine declares no capabilities: the composer discovers them from the
modules that define whatever is on the heap — the model, the world, the
prompt. Adding material changes behavior; code wiring does not."""
from __future__ import annotations

from .compose import Budget, Exhausted, Missing, Trace, compose
from .heap import Heap
from .lang import (Draft, Material, Prompt, Reply, Tokens, Unfaced,
                    note_exchange)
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
            elif isinstance(entity.value, (Reply, Draft, Tokens, Material,
                                           Unfaced)):
                heap.retire(entity)      # turn-local products leave the scene
        heap.advance()
        if previous is not None:
            heap.update(previous, Prompt(text))
        else:
            heap.add(Prompt(text), "prompt")
        limit = budget or Budget(calls=640, patience=96)
        try:
            outcome = compose(Reply, heap, credit=self.model.credit,
                              budget=limit)
            reply, trace = outcome.value.text, outcome.trace
        except (Missing, Exhausted) as error:
            spoken = self._from_gathered(heap, error.trace, limit)
            if spoken is None:
                return fallback, error.trace or Trace(Reply, heap.scope)
            reply, trace = spoken
        self._remember(heap, text, reply)
        return reply, trace

    def _remember(self, heap: Heap, user: str, reply: str) -> None:
        """The turn joins the live model, so the next prompt can continue
        from it. The trained snapshot on the machine is left as it was."""
        if reply == fallback:
            return
        live = [e for e in heap.live() if isinstance(e.value, Model)]
        if not live:
            return
        current = max(live, key=lambda e: e.ident)
        nxt = current.value.branch()
        note_exchange(nxt, user, reply)
        heap.update(current, nxt)

    def _from_gathered(self, heap: Heap, trace: Trace | None,
                       budget: Budget) -> tuple[str, Trace] | None:
        """The search found no facing reply. If opened files grew a model,
        that language may speak. The trained snapshot is not what speaks."""
        if trace is None or not any(
                isinstance(e.value, Model) and e.value.gathered
                for e in heap.live()):
            return None
        heap.add(Unfaced(), "unfaced")
        try:
            outcome = compose(
                Reply, heap, credit=self.model.credit,
                budget=Budget(calls=max(96, budget.calls // 4), patience=8,
                              locality=budget.locality))
        except (Missing, Exhausted):
            return None
        outcome.trace.events = list(trace.events) + outcome.trace.events
        for key, value in trace.counters.items():
            outcome.trace.counters[key] = (
                outcome.trace.counters.get(key, 0) + value)
        return outcome.value.text, outcome.trace
