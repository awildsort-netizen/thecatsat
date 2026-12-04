import unittest

from vessel import Composer, Heap, Missing, examples
from vessel.tests.test_compose import module


class HeapTests(unittest.TestCase):
    def test_adding_an_object_opens_composition_on_same_heap(self):
        library = module('''
@dataclass(frozen=True)
class Resource:
    text: str
def use(resource: Resource) -> str:
    return resource.text.upper()
''')
        engine, heap = Composer(library), Heap()
        with self.assertRaises(Missing):
            engine.solve(library.use, heap=heap)
        original = library.Resource("available")
        handle = heap.add("resource", original)
        self.assertEqual(engine.solve(library.use, heap=heap), "AVAILABLE")
        self.assertIs(heap.get(handle), original)

    def test_same_functions_different_heaps(self):
        library = module('''
def scale(number: int, factor: int) -> str:
    return str(number * factor)
''')
        engine = Composer(library)
        a, b = Heap(), Heap()
        a.provide("number", 4)
        a.provide("factor", 2)
        b.provide("number", 4)
        b.provide("factor", 3)
        self.assertEqual(engine.solve(library.scale, heap=a), "8")
        self.assertEqual(engine.solve(library.scale, heap=b), "12")
        self.assertNotEqual(a.scope, b.scope)

    def test_versioned_update_reapplies_and_invalidates_all_descendants(self):
        library = module('''
@dataclass(frozen=True)
class State:
    value: int
def advance(state: State) -> State:
    return State(min(3, state.value + 1))
def finish(state: State) -> str:
    assert state.value >= 3
    return "done " + str(state.value)
''')
        heap, engine = Heap(), Composer(library)
        handle = heap.provide("state", library.State(0))
        first = engine.explore(library.finish, heap=heap)
        self.assertEqual(first.choose().value, "done 3")
        first_results = {c.node for c in first.candidates}
        heap.update(handle, library.State(9))
        self.assertTrue(all(not heap.nodes[i].active for i in first_results))
        with self.assertRaisesRegex(Missing, "invalidated"):
            first.choose()
        second = engine.explore(library.finish, heap=heap)
        self.assertEqual(second.choose().value, "done 9")
        self.assertEqual(heap.nodes[handle.index].revision, 1)
        self.assertTrue(any(e["kind"] == "apply" and e["function"] == "finish" for e in second.events))

    def test_function_reentry_is_driven_by_new_objects_and_original_survives(self):
        library = module('''
@dataclass(frozen=True)
class Counter:
    value: int
def step(counter: Counter) -> Counter:
    return Counter(min(5, counter.value + 1))
def result(counter: Counter) -> str:
    assert counter.value == 5
    return "five"
''')
        heap, engine = Heap(), Composer(library, max_depth=10)
        original = library.Counter(0)
        handle = heap.add("counter", original)
        search = engine.explore(library.result, heap=heap, stop=lambda s: s == "five")
        self.assertEqual(search.choose().value, "five")
        self.assertIs(heap.get(handle), original)
        self.assertEqual(heap.get(handle).value, 0)
        values = {n.value.value for n in heap.nodes if isinstance(n.value, library.Counter)}
        self.assertEqual(values, set(range(6)))
        self.assertTrue(any(e["kind"] == "apply" and e["reentry"] for e in search.events))
        self.assertIn("heap", search.explain())

    def test_heap_reuse_is_not_reevaluation_and_new_inputs_reopen_search(self):
        library = module('''
def twice(number: int) -> str:
    return str(number * 2)
''')
        engine, heap = Composer(library), Heap()
        handle = heap.provide("number", 4)
        self.assertEqual(engine.solve(library.twice, heap=heap), "8")
        reused = engine.explore(library.twice, heap=heap)
        self.assertEqual(reused.choose().value, "8")
        self.assertFalse(any(e["kind"] == "apply" for e in reused.events))
        heap.update(handle, 5)
        self.assertEqual(engine.solve(library.twice, heap=heap), "10")

    def test_existing_type_goal_reuses_identity_and_constructor_is_fresh(self):
        library = module('''
@dataclass(frozen=True)
class Settings:
    label: str
''')
        original = library.Settings("first")
        heap, engine = Heap(), Composer(library)
        handle = heap.provide("settings", original)
        alias = heap.provide("same_settings", original)
        self.assertEqual(handle, alias)
        self.assertIs(engine.solve(library.Settings, heap=heap), original)
        new = engine.solve(library.Settings, {"label": "second"})
        self.assertIsNot(new, original)
        self.assertEqual(new.label, "second")

    def test_handles_cannot_cross_conversation_scopes(self):
        first, second = Heap(), Heap()
        handle = first.add("private_turn", "local")
        with self.assertRaisesRegex(ValueError, "different heap"):
            second.get(handle)
        self.assertEqual(second.nodes, [])

    def test_numerical_cycle_converges_without_domain_loop(self):
        search = Composer(examples, max_depth=16).explore(examples.root,
                    {"state": examples.RootState(1., 2.)}, stop=lambda _: True)
        self.assertAlmostEqual(search.choose().value ** 2, 2., places=10)
        self.assertGreater(sum(e["kind"] == "reenter" for e in search.events), 1)

    def test_identity_function_records_alias_instead_of_fresh_instance(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    value: str
def identity(item: Item) -> Item:
    return item
''')
        original = library.Item("one")
        search = Composer(library).explore(library.identity, {"item": original})
        self.assertIs(search.choose().value, original)
        self.assertTrue(any(e["kind"] == "add" and e["identity"] == "alias" for e in search.events))

    def test_context_only_scorer_reads_invalidate_scores_after_update(self):
        library = module('''
LEFT = 2
RIGHT = 9
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    preferred = 2 if fit.context.get("mood") == "left" else 9
    return Evidence(4 if fit.value == preferred else 0, "contextual preference")
''')
        engine, heap = Composer(library), Heap()
        handle = heap.provide("mood", "left")
        before = engine.explore(library.display, heap=heap)
        self.assertEqual(before.choose().value, "2")
        heap.update(handle, "right")
        with self.assertRaises(Missing):
            before.choose()
        after = engine.explore(library.display, heap=heap)
        self.assertEqual(after.choose().value, "9")
        self.assertTrue(any(handle.index in e.get("score_dependencies", []) for e in after.events))

    def test_pause_at_goal_and_continue_heap_with_a_new_goal(self):
        library = module('''
@dataclass(frozen=True)
class State:
    value: int
def step(state: State) -> State:
    return State(state.value + 1)
def four(state: State) -> str:
    assert state.value == 4
    return "four"
def six(state: State) -> bytes:
    assert state.value == 6
    return b"six"
''')
        heap, engine = Heap(), Composer(library, max_depth=12)
        heap.add("state", library.State(0))
        self.assertEqual(engine.solve(library.four, heap=heap, stop=lambda s: s == "four"), "four")
        self.assertEqual(engine.solve(library.six, heap=heap, stop=lambda s: s == b"six"), b"six")


if __name__ == "__main__":
    unittest.main()
