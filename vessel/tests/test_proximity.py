import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from vessel import Composer, Heap, Missing, Ambiguous, Exhausted
from vessel.tests.test_compose import module
from vessel import world


def neighborhoods(search, function, parameter):
    return [event for event in search.events if event["kind"] == "neighborhood"
            and event["function"] == function and event["parameter"] == parameter]


class ContextualProximityTests(unittest.TestCase):
    def test_better_supported_result_survives_long_productive_recurrence(self):
        for steps, advance, complete, binding in ((3, "advance", "complete", "start"),
                                                   (120, "advance", "complete", "start"),
                                                   (137, "shift", "settle", "elsewhere")):
            with self.subTest(steps=steps, advance=advance, binding=binding):
                library = module(f'''
@dataclass(frozen=True)
class State:
    remaining: int
@dataclass(frozen=True)
class Result:
    label: str
def {advance}(state: State) -> State:
    assert state.remaining > 0
    return State(state.remaining - 1)
def {complete}(state: State) -> Result:
    assert state.remaining == 0
    return Result("verified")
def quick(state: State) -> Result:
    return Result("guess")
def show(result: Result) -> str:
    return result.label
def quality(fit: Fit) -> Evidence:
    supported = isinstance(fit.value, Result) and fit.value.label == "verified"
    return Evidence(.75 if supported else 0, "stronger final evidence")
''')
                search = Composer(library, width=2, horizon=8, max_depth=steps+5,
                                  max_calls=8*steps+40).explore(library.show,
                                  {binding: library.State(steps)})
                self.assertEqual({candidate.value for candidate in search.candidates}, {"guess", "verified"})
                self.assertEqual(search.choose().value, "verified")

    def test_missing_scorer_context_activates_an_otherwise_unneeded_producer(self):
        library = module('''
@dataclass(frozen=True)
class Seed:
    text: str
@dataclass(frozen=True)
class Choice:
    label: str
def display(number: int) -> str:
    return str(number)
def derive(seed: Seed) -> Choice:
    return Choice("left")
def preference(fit: Fit) -> Evidence:
    if not isinstance(fit.value, int):
        return Evidence(0, "neutral")
    choice = fit.context.find(Choice)
    preferred = 2 if choice is not None and choice.label == "left" else 9
    return Evidence(4 if fit.value == preferred else 0, "typed scoring dependency")
''')
        search = Composer(library, max_depth=10).explore(library.display,
                    {"left": 2, "right": 9, "seed": library.Seed("available")})
        self.assertEqual(search.choose().value, "2")
        self.assertTrue(any(isinstance(node.value, library.Choice) for node in search.nodes))
        self.assertTrue(any(event["kind"] == "context_request" for event in search.events))

    def test_unchanged_small_context_does_not_rescan_for_unrelated_heap_growth(self):
        library = module('''
@dataclass(frozen=True)
class Choice:
    label: str
''')
        heap = Heap()
        choice = heap.provide("choice", library.Choice("left"))
        signature = heap.typed_signature(library.Choice, "choice", "", 8)
        query = (library.Choice, "choice", "", 8, signature)
        derived = []
        for index in range(200):
            handle = heap.add("dependent", str(index))
            derived.append(handle.index)
            heap.record_scoring_context(handle.index, (), queries=(query,))
        with patch.object(heap, "nearby", wraps=heap.nearby) as nearby:
            for index in range(50):
                heap.add("elsewhere", index)
                heap.refresh_scoring_context()
            self.assertLessEqual(nearby.call_count, 2)
        self.assertTrue(all(heap.nodes[index].active for index in derived))
        heap.update(choice, library.Choice("right"))
        heap.refresh_scoring_context()
        self.assertTrue(all(not heap.nodes[index].active for index in derived))

    def test_optional_wall_time_guard_reports_a_budget_without_a_canned_result(self):
        library = module('''
def display(number: int) -> str:
    return str(number)
''')
        search = Composer(library, max_seconds=1e-12).explore(library.display, {"number": 3})
        with self.assertRaises(Exhausted):
            search.choose()
        self.assertTrue(any(event["kind"] == "budget" and "wall-time" in event["reason"] for event in search.events))

    def test_same_objects_are_nearer_different_parameters(self):
        library = module('''
def combine(left: str, right: str) -> bytes:
    return (left + "/" + right).encode()
''')
        heap = Heap()
        left = heap.provide("left", "alpha")
        right = heap.provide("right", "beta")
        search = Composer(library).explore(library.combine, heap=heap)
        self.assertEqual(search.choose().value, b"alpha/beta")
        l = neighborhoods(search, "combine", "left")[0]
        r = neighborhoods(search, "combine", "right")[0]
        self.assertEqual(l["candidates"][0]["object"], left.index)
        self.assertEqual(r["candidates"][0]["object"], right.index)
        self.assertGreater(l["candidates"][0]["proximity"], l["candidates"][1]["proximity"])
        self.assertFalse(search.explain()["proximity"]["metric_distance"])

    def test_context_update_reshapes_neighborhood_and_invalidates_old_results(self):
        library = module('''
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    chosen = 2 if fit.context.get("mood") == "left" else 9
    return Evidence(4 if fit.value == chosen else 0, "contextual proximity")
''')
        heap = Heap()
        left = heap.provide("left", 2)
        right = heap.provide("right", 9)
        mood = heap.provide("mood", "left")
        engine = Composer(library)
        first = engine.explore(library.display, heap=heap)
        self.assertEqual(first.choose().value, "2")
        self.assertEqual(neighborhoods(first, "display", "number")[0]["candidates"][0]["object"], left.index)
        heap.update(mood, "right")
        second = engine.explore(library.display, heap=heap)
        self.assertEqual(second.choose().value, "9")
        near = neighborhoods(second, "display", "number")[0]["candidates"][0]
        self.assertEqual(near["object"], right.index)
        self.assertIn({"object": mood.index, "revision": 1}, near["context"])
        with self.assertRaises(Missing):
            first.choose()
        separate = Heap()
        separate.provide("left", 2)
        separate.provide("right", 9)
        separate.provide("mood", "left")
        isolated = engine.explore(library.display, heap=separate)
        self.assertEqual(isolated.choose().value, "2")
        self.assertNotEqual(neighborhoods(second, "display", "number")[0]["scope"],
                            neighborhoods(isolated, "display", "number")[0]["scope"])

    def test_product_inherits_input_and_function_proximity_inspectably(self):
        library = module('''
@dataclass(frozen=True)
class Product:
    label: str
def produce(seed: str) -> Product:
    return Product(seed.upper())
def finish(product: Product) -> str:
    return product.label
''')
        search = Composer(library).explore(library.finish, {"seed": "value"})
        self.assertEqual(search.choose().value, "VALUE")
        produced = next(event for event in search.events if event["kind"] == "apply" and event["function"] == "produce")
        near = next(item for event in neighborhoods(search, "finish", "product") for item in event["candidates"]
                    if item["object"] == produced["output"])
        self.assertAlmostEqual(near["inherited"], produced["locality"]["product_proximity"] * .15)
        self.assertAlmostEqual(near["proximity"], near["direct"] + near["inherited"])
        source_neighborhood = neighborhoods(search, "produce", "seed")[0]
        self.assertEqual(produced["parameter_neighborhoods"]["seed"], source_neighborhood["event"])
        self.assertTrue(any(reason.startswith("inherited-proximity:") for reason in near["evidence"]))

    def test_neighborhood_trace_reports_beam_membership_without_duplicate_waves(self):
        library = module('''
def choose(number: int) -> str:
    return str(number)
''')
        search = Composer(library, width=2).explore(library.choose, {"a": 1, "b": 2, "c": 3})
        events = neighborhoods(search, "choose", "number")
        self.assertEqual(len(events), 1)
        self.assertEqual(len(events[0]["candidates"]), 3)
        self.assertEqual(sum(candidate["beam"] for candidate in events[0]["candidates"]), 2)
        self.assertTrue(all("revision" in candidate for candidate in events[0]["candidates"]))

    def test_new_objects_add_parameter_neighbors_after_a_function_application(self):
        library = module('''
@dataclass(frozen=True)
class Token:
    value: str
def make(text: str) -> Token:
    return Token(text)
def read(token: Token) -> bytes:
    return token.value.encode()
''')
        search = Composer(library).explore(library.read, {"text": "new"})
        self.assertEqual(search.choose().value, b"new")
        events = neighborhoods(search, "read", "token")
        self.assertEqual(events[0]["candidates"], [])
        self.assertTrue(events[-1]["candidates"])

    def test_missing_context_binding_appearing_changes_neighborhood(self):
        library = module('''
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    chosen = 2 if fit.context.get("mood") == "left" else 9
    return Evidence(4 if fit.value == chosen else 0, "contextual proximity")
''')
        heap, engine = Heap(), Composer(library)
        heap.provide("left", 2)
        heap.provide("right", 9)
        before = engine.explore(library.display, heap=heap)
        self.assertEqual(before.choose().value, "9")
        heap.provide("mood", "left")
        after = engine.explore(library.display, heap=heap)
        self.assertEqual(after.choose().value, "2")
        self.assertTrue(any(event["kind"] == "invalidate" for event in after.events))
        with self.assertRaises(Missing):
            before.choose()

    def test_contextual_default_can_move_in_and_out_of_reach(self):
        library = module('''
def display(number: int = 9) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    chosen = 2 if fit.context.get("mood") == "left" else 9
    return Evidence(4 if fit.value == chosen else 0, "contextual proximity")
''')
        heap, engine = Heap(), Composer(library)
        heap.provide("left", 2)
        mood = heap.provide("mood", "left")
        self.assertEqual(engine.solve(library.display, heap=heap), "2")
        heap.update(mood, "right")
        default = engine.explore(library.display, heap=heap)
        self.assertEqual(default.choose().value, "9")
        heap.update(mood, "left")
        self.assertEqual(engine.solve(library.display, heap=heap), "2")
        with self.assertRaises(Missing):
            default.choose()

    def test_typed_context_lookup_survives_renaming_bindings_and_tracks_absence(self):
        library = module('''
@dataclass(frozen=True)
class Choice:
    preferred: int
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    choice = fit.context.find(Choice)
    preferred = choice.preferred if choice is not None else 9
    return Evidence(4 if fit.value == preferred else 0, "typed contextual proximity")
''')
        heap, engine = Heap(), Composer(library)
        heap.provide("left", 2)
        heap.provide("right", 9)
        before = engine.explore(library.display, heap=heap)
        self.assertEqual(before.choose().value, "9")
        choice = heap.provide("an_arbitrary_binding_name", library.Choice(2))
        self.assertEqual(engine.solve(library.display, heap=heap), "2")
        heap.bindings.pop("an_arbitrary_binding_name")
        heap.reuse(choice, name="a_completely_different_name")
        self.assertEqual(engine.solve(library.display, heap=heap), "2")
        with self.assertRaises(Missing):
            before.choose()
        heap.provide("another_choice", library.Choice(9))
        with self.assertRaisesRegex(Ambiguous, "context objects"):
            engine.explore(library.display, heap=heap)

    def test_new_derived_context_reshapes_scores_during_the_same_exploration(self):
        library = module('''
@dataclass(frozen=True)
class Choice:
    preferred: int
@dataclass(frozen=True)
class Seed:
    label: str
def display(number: int) -> str:
    return str(number)
def optional_number(choice: Choice) -> int:
    return choice.preferred
def provide_choice(seed: Seed) -> Choice:
    return Choice(2)
def preference(fit: Fit) -> Evidence:
    if not isinstance(fit.value, int):
        return Evidence(0, "neutral")
    choice = fit.context.find(Choice)
    preferred = choice.preferred if choice is not None else 9
    return Evidence(4 if fit.value == preferred else 0, "typed medium proximity")
''')
        search = Composer(library, max_depth=10).explore(library.display,
                    {"left": 2, "right": 9, "seed": library.Seed("derive")})
        self.assertEqual(search.choose().value, "2")
        self.assertTrue(any(event["kind"] == "invalidate" for event in search.events))
        neighborhood_events = neighborhoods(search, "display", "number")
        queries = [query for event in neighborhood_events for candidate in event["candidates"]
                   for query in candidate["medium_queries"]]
        self.assertTrue(any(not query["objects"] for query in queries))
        self.assertTrue(any(query["objects"] for query in queries))

    def test_explicit_context_precedes_derived_typed_alternatives(self):
        library = module('''
@dataclass(frozen=True)
class Choice:
    preferred: int
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    choice = fit.context.find(Choice)
    return Evidence(4 if fit.value == choice.preferred else 0, "explicit typed scope")
''')
        heap = Heap()
        heap.add("derived_choice", library.Choice(9), producer="some.capability")
        heap.provide("an_explicit_choice", library.Choice(2))
        heap.provide("left", 2)
        heap.provide("right", 9)
        self.assertEqual(Composer(library).solve(library.display, heap=heap), "2")

    def test_explicit_world_revision_reopens_a_same_query_for_new_file_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "signal.txt"
            path.write_text("Copper signal.", encoding="utf-8")
            medium, heap = world.World((folder,)), Heap()
            handle = heap.provide("world", medium)
            heap.provide("compass", world.Compass("signal"))
            engine = Composer(world, max_depth=10, max_calls=100)
            first = engine.solve(world.document, heap=heap)
            self.assertEqual(first.document.text, "Copper signal.")
            path.write_text("Silver signal.", encoding="utf-8")
            heap.update(handle, medium)
            second = engine.solve(world.document, heap=heap)
            self.assertEqual(second.document.text, "Silver signal.")
            self.assertGreater(heap.epoch, 0)

    def test_enumerated_context_tracks_new_alias_without_new_object_identity(self):
        library = module('''
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    chosen = 2 if "extra" in fit.context.keys() else 9
    return Evidence(4 if fit.value == chosen else 0, "context keys")
''')
        heap, engine = Heap(), Composer(library)
        left = heap.provide("left", 2)
        heap.provide("right", 9)
        self.assertEqual(engine.solve(library.display, heap=heap), "9")
        heap.reuse(left, name="extra")
        self.assertEqual(engine.solve(library.display, heap=heap), "2")

    def test_thousands_of_far_objects_are_not_all_scored(self):
        library = module('''
CALLS = []
def display(number: int) -> str:
    return str(number)
def measurement(fit: Fit) -> Evidence:
    CALLS.append(fit.value)
    return Evidence(0, "measured local candidate")
''')
        heap = Heap()
        for index in range(5000):
            heap.add("far_" + str(index), index)
        heap.provide("number", 7001)
        search = Composer(library, horizon=8, width=1, max_calls=1).explore(library.display, heap=heap)
        self.assertEqual(search.choose().value, "7001")
        self.assertLessEqual(len(library.CALLS), 8)
        local = neighborhoods(search, "display", "number")[0]
        self.assertEqual(local["horizon"], 8)
        self.assertLessEqual(local["queried"], 8)
        self.assertLess(local["screened"], 100)
        self.assertGreater(local["deferred"], 4900)

    def test_explicit_focus_can_bring_a_previously_far_object_into_horizon(self):
        library = module('''
def display(number: int) -> str:
    return str(number)
def preference(fit: Fit) -> Evidence:
    return Evidence(5 if fit.value == 7001 else 0, "useful when reachable")
''')
        heap, engine = Heap(), Composer(library, horizon=4, width=1)
        distant = heap.add("distant", 7001)
        for index in range(100):
            heap.add("elsewhere_" + str(index), index)
        first = engine.explore(library.display, heap=heap)
        self.assertNotEqual(first.choose().value, "7001")
        second = engine.explore(library.display, heap=heap, focus=distant)
        self.assertEqual(second.choose().value, "7001")
        self.assertTrue(any(event["position"] == distant.index for event in neighborhoods(second, "display", "number")))

    def test_indexes_remove_invalid_objects_and_follow_changed_runtime_types(self):
        heap = Heap()
        handle = heap.add("value", "old")
        child = heap.add("child", "derived", parents=(handle.index,))
        heap.update(handle, 4)
        strings, _ = heap.nearby(str, "value", "", limit=8)
        numbers, _ = heap.nearby(int, "value", "", limit=8)
        self.assertNotIn(handle.index, strings)
        self.assertNotIn(child.index, strings)
        self.assertIn(handle.index, numbers)

    def test_explicit_replacement_detaches_previous_causal_edges(self):
        heap = Heap()
        parent = heap.add("parent", 1)
        derived = heap.add("derived", 2, parents=(parent.index,))
        heap.update(derived, 9)
        heap.update(parent, 3)
        self.assertEqual(heap.get(derived), 9)
        self.assertTrue(heap.nodes[derived.index].active)

    def test_repeated_state_under_changed_companion_is_a_spiral_not_immediate_stall(self):
        library = module('''
@dataclass(frozen=True)
class State:
    value: str
@dataclass(frozen=True)
class Phase:
    value: int
def advance(phase: Phase) -> Phase:
    return Phase(min(2, phase.value + 1))
def revisit(state: State, phase: Phase) -> State:
    return State(state.value)
def finish(state: State, phase: Phase) -> str:
    assert phase.value == 2
    return "finished " + state.value
''')
        search = Composer(library, max_depth=10).explore(library.finish,
                    {"state": library.State("same"), "phase": library.Phase(0)})
        self.assertEqual(search.choose().value, "finished same")
        applications = [event for event in search.events if event["kind"] == "apply" and event["function"] == "revisit"]
        phases = {search.nodes[event["arguments"]["phase"]].value.value for event in applications}
        self.assertIn(2, phases)
        self.assertTrue(any(event["kind"] == "spiral" for event in search.events))
        self.assertTrue(any(event["kind"] == "stall" for event in search.events))


if __name__ == "__main__":
    unittest.main()
