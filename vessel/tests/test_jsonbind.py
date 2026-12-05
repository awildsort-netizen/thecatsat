import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from vessel import Budget, Heap, Missing, compose
from vessel.json.bind import Ambiguous, Shape, fulfill
from vessel.json.seam import Chunk
from vessel.world import Document, World

CREW = ('[\n'
        '  {"name": "Ada", "role": "composer", "score": 10},\n'
        '  {"name": "Joel", "role": "navigator", "score": 12}\n'
        ']')


@dataclass(frozen=True)
class CrewMember:
    name: str
    role: str


@dataclass(frozen=True)
class Scored:
    name: str
    score: float          # the JSON carries ints; widening is legitimate


@dataclass(frozen=True)
class Bird:
    name: str
    wingspan: float       # nobody aboard has one


@dataclass(frozen=True)
class Engine:
    kind: str
    rating: int


@dataclass(frozen=True)
class Ship:
    name: str
    engine: Engine        # a nested requested structure


def describe_crew(members: list[CrewMember]) -> str:
    return ", ".join(f"{m.name} the {m.role}" for m in members)


def describe_person(person: CrewMember) -> str:
    return f"{person.name} is the {person.role}"


def _crew_heap() -> Heap:
    heap = Heap("crew")
    heap.add(Document(CREW, "crew.record"), "document")
    return heap


class OrdinarySignatureTest(unittest.TestCase):
    """The caller's ordinary signature is the observation request: no
    loadCrew function, no adapter, no registration, no parsing pipeline."""

    def test_a_list_signature_is_satisfied_from_the_document(self):
        said = fulfill(describe_crew, _crew_heap())
        self.assertEqual(said, "Ada the composer, Joel the navigator")

    def test_extra_json_fields_are_ignored_by_a_permitted_projection(self):
        # "score" is present in every record and absent from CrewMember;
        # projection succeeds anyway, without inventing a field.
        def collect(members: list[CrewMember]) -> list:
            return members
        members = fulfill(collect, _crew_heap())
        self.assertEqual(members, [CrewMember("Ada", "composer"),
                                   CrewMember("Joel", "navigator")])
        self.assertFalse(hasattr(members[0], "score"))

    def test_order_follows_the_document(self):
        def names(members: list[CrewMember]) -> str:
            return "/".join(m.name for m in members)
        self.assertEqual(fulfill(names, _crew_heap()), "Ada/Joel")

    def test_the_trace_shows_reading_matching_and_projection(self):
        heap = _crew_heap()
        heap.add(Shape.of(CrewMember), "shape")
        out = compose(CrewMember, heap, budget=Budget(calls=1024, patience=8))
        route = {e["capability"] for e in out.trace.events
                 if e["kind"] == "call"}
        self.assertIn("match_shape", route)
        self.assertIn("project", route)
        self.assertTrue(any(c.startswith(("take_", "open_", "close_"))
                            for c in route))

    def test_from_a_file_in_the_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "crew.json").write_text(CREW, encoding="utf-8")
            heap = Heap("crew")
            heap.add(World.at(tmp), "world")
            said = fulfill(describe_crew, heap,
                           budget=Budget(calls=2048, patience=8))
        self.assertEqual(said, "Ada the composer, Joel the navigator")


class SingularBindingTest(unittest.TestCase):
    """Several objects can satisfy a singular request: context may justify a
    choice; otherwise the ambiguity is preserved, never silently resolved."""

    def test_unjustified_choice_is_reported_as_ambiguous(self):
        with self.assertRaises(Ambiguous) as caught:
            fulfill(describe_person, _crew_heap())
        self.assertIn("CrewMember", str(caught.exception))

    def test_context_justifies_a_selection(self):
        said = fulfill(describe_person, _crew_heap(), hint="the navigator")
        self.assertEqual(said, "Joel is the navigator")
        other = fulfill(describe_person, _crew_heap(), hint="ada")
        self.assertEqual(other, "Ada is the composer")

    def test_a_tie_between_candidates_stays_ambiguous(self):
        with self.assertRaises(Ambiguous):
            fulfill(describe_person, _crew_heap(), hint="crew")

    def test_a_single_suitable_object_needs_no_justification(self):
        heap = Heap("solo")
        heap.add(Document('{"name": "Ada", "role": "composer"}',
                          "solo.record"), "document")
        self.assertEqual(fulfill(describe_person, heap),
                         "Ada is the composer")


class StructuralRulesTest(unittest.TestCase):
    """Missing required fields and wrong types make a candidate unsuitable;
    legitimate conversions are allowed; null never stands in for unknown."""

    def test_missing_required_fields_are_unsuitable(self):
        def describe(bird: Bird) -> str:
            return bird.name
        with self.assertRaises(Missing):
            fulfill(describe, _crew_heap(), budget=Budget(calls=384))

    def test_int_widens_to_float_as_a_legitimate_conversion(self):
        def tally(entries: list[Scored]) -> float:
            return sum(e.score for e in entries)
        self.assertEqual(fulfill(tally, _crew_heap()), 22.0)

    def test_wrong_types_are_unsuitable(self):
        @dataclass(frozen=True)
        class Misnamed:
            name: bool    # "Ada" is not a boolean
            role: str

        def describe(one: Misnamed) -> str:
            return one.role
        with self.assertRaises(Missing):
            fulfill(describe, _crew_heap(), budget=Budget(calls=384))

    def test_null_does_not_satisfy_a_required_string(self):
        heap = Heap("nulls")
        heap.add(Document('[{"name": null, "role": "ghost"}]', "n.record"),
                 "document")
        with self.assertRaises(Missing):
            fulfill(describe_person, heap, budget=Budget(calls=384))

    def test_nested_structures_are_constructed_where_evidence_permits(self):
        heap = Heap("ships")
        heap.add(Document(
            '{"name": "Vessel", "engine": {"kind": "sail", "rating": 7},'
            ' "launched": 1897}', "ship.record"), "document")

        def describe(ship: Ship) -> str:
            return f"{ship.name} runs a {ship.engine.kind} rated {ship.engine.rating}"
        self.assertEqual(fulfill(describe, heap),
                         "Vessel runs a sail rated 7")


class FragmentConsumerTest(unittest.TestCase):
    """A consumer that only needs fields available in a fragment does not
    force a complete document join."""

    def test_binding_from_an_incomplete_document(self):
        # Only the opening chunk ever arrives: Ada is complete, Joel is not.
        head = CREW[:58]
        self.assertIn('"role": "composer"', head)
        heap = Heap("partial")
        heap.add(Chunk(head, 0, len(CREW), "crew.record"), "chunk")
        said = fulfill(describe_person, heap,
                       budget=Budget(calls=512, patience=8))
        self.assertEqual(said, "Ada is the composer")


if __name__ == "__main__":
    unittest.main()
