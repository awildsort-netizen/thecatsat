import json as trusted
import unittest
from pathlib import Path

from vessel import Budget, Heap, Missing, compose
from vessel.groove import carve
from vessel.json.read import Json
from vessel.learn import train
from vessel.world import Document

SAMPLES = Path(__file__).parent.parent / "samples"


def trained():
    if not hasattr(trained, "model"):
        trained.model = train(SAMPLES)                     # type: ignore
    return trained.model                                   # type: ignore


class CarvingTest(unittest.TestCase):
    def test_source_is_generated_from_affinities_in_strength_order(self):
        lane = carve({"b:state<p": 0.4, "a:state<p": 0.9, "c:other<q": 0.2,
                      "capability_only": 1.0, "role=thing": 0.5})
        self.assertEqual(lane.table["p"], ("a", "b"))
        self.assertEqual(lane.table["q"], ("c",))
        self.assertIn("def follow(producer, attempt):", lane.source)
        self.assertIn("attempt('a') or attempt('b')", lane.source)

    def test_generated_dispatch_tries_successors_in_order(self):
        lane = carve({"second:x<p": 0.1, "first:x<p": 2.0})
        tried = []

        def attempt(name):
            tried.append(name)
            return "ridden" if name == "second" else None

        self.assertEqual(lane.follow("p", attempt), "ridden")
        self.assertEqual(tried, ["first", "second"])
        self.assertIsNone(lane.follow("unknown", attempt))

    def test_nothing_learned_carves_nothing(self):
        self.assertIsNone(carve({}))
        self.assertIsNone(carve(None))
        self.assertIsNone(carve({"cap_credit_only": 1.0}))


class RiddenJourneyTest(unittest.TestCase):
    """A groove is a cache: same destination, fewer scored rounds, full
    provenance — and no groove at all without learned affinities."""

    TEXT = ('{"beds": {"rosemary": {"soil": "sandy"}}, "rows": 4, '
            '"tags": ["a", true, null], "depth": -2.5}')

    def read(self, credit):
        heap = Heap("reading")
        heap.add(Document(self.TEXT, "data.json"), "document")
        return compose(Json, heap, credit=credit, budget=Budget(calls=2000))

    def test_same_destination_with_and_without_grooves(self):
        ridden = self.read(trained().credit)
        walked = self.read(None)
        expected = trusted.loads(self.TEXT)
        self.assertEqual(ridden.value.value, expected)
        self.assertEqual(walked.value.value, expected)
        self.assertGreater(ridden.trace.counters["groove"], 0)
        self.assertEqual(walked.trace.counters["groove"], 0)
        self.assertLess(ridden.trace.counters["calls"],
                        walked.trace.counters["calls"])

    def test_ridden_products_keep_provenance(self):
        out = self.read(trained().credit)
        ridden = [e for e in out.trace.events if e["kind"] == "ridden"]
        self.assertTrue(ridden)
        ancestry = out.trace.winner["ancestry"]
        self.assertTrue(any(a["producer"] for a in ancestry))

    def test_malformed_text_still_fails_cleanly_in_a_groove(self):
        heap = Heap("reading")
        heap.add(Document('{"a": {"b": }', "bad.json"), "document")
        with self.assertRaises(Missing):
            compose(Json, heap, credit=trained().credit,
                    budget=Budget(calls=600))


if __name__ == "__main__":
    unittest.main()
