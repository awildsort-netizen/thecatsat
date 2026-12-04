import linecache
import sys
import types
import unittest

from vessel.compose import Composer, Example, Missing, Ambiguous, Stalled, Exhausted


def module(source):
    """Create a real module; discovery sees definitions, never a provider list."""
    name = "vessel_example_" + str(len(sys.modules))
    path = "<" + name + ">"
    source = "from dataclasses import dataclass\nfrom vessel.compose import Fit, Evidence\n" + source
    result = types.ModuleType(name)
    sys.modules[name] = result
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    exec(compile(source, path, "exec"), result.__dict__)
    return result


class CompositionTests(unittest.TestCase):
    def test_unrelated_scalar_field_does_not_replace_a_definition_default(self):
        library = module('''
@dataclass(frozen=True)
class State:
    branch: int
def show(state: State, limit: int = 3) -> str:
    return str(limit)
''')
        result = Composer(library).explore(library.show, {"state": library.State(0)})
        self.assertEqual({c.value for c in result.candidates}, {"3"})

    def test_signature_growth_injects_primitives_and_object_fields(self):
        library = module('''
@dataclass
class Settings:
    greeting: str
    repetitions: int

def announce(greeting: str) -> str:
    return greeting
''')
        settings = library.Settings("Ahoy", 3)
        self.assertEqual(Composer(library).solve(library.announce, {"settings": settings}), "Ahoy")
        # Only the function changes; the module is rescanned. Caller and settings
        # remain exactly the same, including the already-available numeric field.
        exec("def announce(greeting: str, repetitions: int) -> str:\n    return greeting * repetitions", library.__dict__)
        self.assertEqual(Composer(library).solve(library.announce, {"settings": settings}), "AhoyAhoyAhoy")

    def test_module_constants_and_dataclass_constructor(self):
        library = module('''
TITLE = "Vessel"
CAPACITY = 12
@dataclass
class Configuration:
    title: str
    capacity: int
''')
        result = Composer(library).solve(library.Configuration)
        self.assertEqual((result.title, result.capacity), ("Vessel", 12))

    def test_implicit_object_dependency_is_constructed_from_fields(self):
        library = module('''
PREFIX = "go"
COUNT = 2
@dataclass
class Settings:
    prefix: str
    count: int
def display(settings: Settings) -> str:
    return settings.prefix * settings.count
''')
        self.assertEqual(Composer(library).solve(library.display), "gogo")

    def test_examples_choose_alternative_without_registration(self):
        library = module('''
def lower(text: str) -> str:
    return text.lower()
def upper(text: str) -> str:
    return text.upper()
''')
        engine = Composer(library, max_depth=3)
        with self.assertRaises(Ambiguous):
            engine.solve(str, {"text": "Mixed"})
        report = engine.learn([Example(str, {"text": "Mixed"}, "MIXED")])
        self.assertGreater(report[0]["exact"], 0)
        # Unseen input; examples reward functions rather than looking up outputs.
        self.assertEqual(engine.solve(str, {"text": "Fresh"}), "FRESH")

    def test_discovered_scorer_changes_argument_fit(self):
        library = module('''
def consume(number: int) -> str:
    return str(number)
def prefer(fit: Fit) -> Evidence:
    return Evidence(3 if fit.value == 9 else 0, "nine fits this context")
''')
        result = Composer(library).explore(library.consume, {"left": 2, "right": 9})
        self.assertEqual(result.choose().value, "9")
        self.assertIn("nine fits this context", str(result.explain()))

    def test_execution_orders_repair_before_consumption(self):
        library = module('''
@dataclass(frozen=True)
class Box:
    text: str | None
def establish(value: Box) -> Box:
    return Box("sprout") if value.text is None else value
def consume(value: Box) -> str:
    return value.text.upper()
''')
        result = Composer(library).explore(library.consume, {"value": library.Box(None)})
        self.assertEqual(result.choose().value, "SPROUT")
        self.assertEqual([k.rsplit(".", 1)[-1] for k in result.choose().route], ["establish", "consume"])
        self.assertTrue(any(e["kind"] == "reject" for e in result.events))
        self.assertIn("body-uses-text", str(result.explain()))

    def test_productive_cycle_with_two_nodes_and_lazy_stop(self):
        library = module('''
@dataclass(frozen=True)
class A:
    value: int
@dataclass(frozen=True)
class B:
    value: int
def increment(state: A) -> B:
    return B(state.value + 1)
def feedback(state: B) -> A:
    return A(state.value)
def done(state: A) -> str:
    assert state.value >= 4, "not yet four"
    return "reached " + str(state.value)
''')
        engine = Composer(library, max_depth=15)
        result = engine.explore(library.done, {"state": library.A(0)}, stop=lambda v: v == "reached 4")
        self.assertEqual(result.choose().value, "reached 4")
        self.assertTrue(any(e["kind"] == "reenter" for e in result.events))
        self.assertEqual(result.events[-1]["kind"], "stop")

    def test_unchanged_and_oscillating_states_stall(self):
        for body in ("state.value", "1 - state.value"):
            with self.subTest(body=body):
                library = module('''
@dataclass(frozen=True)
class State:
    value: int
def repeat(state: State) -> State:
    return State(''' + body + ''')
def finish(state: State) -> str:
    assert state.value > 5, "need a larger state"
    return "finished"
''')
                with self.assertRaisesRegex(Stalled, "re-entry repeated a state"):
                    Composer(library).solve(library.finish, {"state": library.State(0)})

    def test_diverging_cycle_reports_budget_not_unsatisfiability(self):
        library = module('''
@dataclass(frozen=True)
class State:
    value: int
def increase(state: State) -> State:
    return State(state.value + 1)
def finish(state: State) -> str:
    assert state.value < 0
    return "done"
''')
        with self.assertRaises(Exhausted):
            Composer(library, max_depth=4).solve(library.finish, {"state": library.State(0)})

    def test_missing_and_ambiguity_are_clear(self):
        library = module('''
def consume(required: bytes) -> str:
    return required.decode()
''')
        with self.assertRaisesRegex(Missing, "consume.required"):
            Composer(library).solve(library.consume)
        library = module('''
def left() -> str:
    return "left"
def right() -> str:
    return "right"
''')
        with self.assertRaisesRegex(Ambiguous, "Equal evidence"):
            Composer(library).solve(str)

    def test_container_types_and_bool_are_checked(self):
        library = module('''
def total(numbers: list[int]) -> int:
    return sum(numbers)
''')
        self.assertEqual(Composer(library).solve(library.total, {"numbers": [2, 5]}), 7)
        with self.assertRaises(Missing):
            Composer(library).solve(library.total, {"numbers": [True, "bad"]})


if __name__ == "__main__":
    unittest.main()
