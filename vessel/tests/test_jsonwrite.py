import json as trusted
import unittest
from contextlib import contextmanager

from vessel import Budget, Heap, Missing, compose
from vessel.json.read import Json
from vessel.json.seam import FieldAsk
from vessel.json.write import Observation, ToWrite, _equivalent
from vessel.world import Document


@contextmanager
def no_trusted_json():
    """Inside a composed operation, stdlib JSON raises. Fixtures and
    verification happen outside this guard; the route must not."""
    def forbid(*args, **kwargs):
        raise AssertionError("trusted stdlib JSON used inside a composed route")
    spots = [(trusted, "loads"), (trusted, "dumps"),
             (trusted, "load"), (trusted, "dump"),
             (trusted.JSONDecoder, "decode"), (trusted.JSONDecoder, "raw_decode"),
             (trusted.JSONEncoder, "encode"), (trusted.JSONEncoder, "iterencode")]
    saved = [(obj, name, getattr(obj, name)) for obj, name in spots]
    for obj, name in spots:
        setattr(obj, name, forbid)
    try:
        yield
    finally:
        for obj, name, fn in saved:
            setattr(obj, name, fn)


def composed_write(value, canonical=False, calls=2048) -> Observation:
    heap = Heap("writing")
    heap.add(ToWrite(value, "memory", canonical), "request")
    return compose(Observation, heap, budget=Budget(calls=calls)).value


def composed_read(text: str, calls=2048):
    heap = Heap("reading")
    heap.add(Document(text, "doc.json"), "document")
    return compose(Json, heap, budget=Budget(calls=calls)).value.value


VALUES = [
    {"a": 1, "b": [True, None, -2.5e2], "c": {"d": 'x"y\\z\né'}},
    [], {}, "", "plain", 0, -1, 10 ** 20, 0.1, True, False, None,
    [[["deep"]], {"k": []}],
    {"unicode": "\u00e9\u2603", "controls": "a\tb\nc"},
]

DOCUMENTS = [
    '{"server": {"host": "harbor", "port": 8080, "tls": true}}',
    '[1, -2.5e2, 0, "three", null, false]',
    '{"escaped": "a\\"b\\\\c\\nd\\u00e9"}',
]


class SemanticRoundTripTest(unittest.TestCase):
    """decode(encode(value)) ~ value and encode(decode(document)) decodes
    back equivalent — through composed routes only, trusted JSON barred."""

    def test_decode_of_encode_is_equivalent(self):
        for value in VALUES:
            with self.subTest(value=value):
                with no_trusted_json():
                    back = composed_read(composed_write(value).text)
                self.assertTrue(_equivalent(back, value), (value, back))

    def test_encode_of_decode_is_valid_and_equivalent(self):
        for text in DOCUMENTS:
            with self.subTest(text=text):
                with no_trusted_json():
                    decoded = composed_read(text)
                    observed = composed_write(decoded)
                # Trusted JSON is the external oracle, outside the route.
                self.assertTrue(_equivalent(trusted.loads(observed.text),
                                            trusted.loads(text)))

    def test_the_observation_is_inspectable(self):
        with no_trusted_json():
            observed = composed_write({"port": 8080})
        self.assertTrue(observed.valid)
        self.assertTrue(observed.complete)
        self.assertEqual(observed.source, {"port": 8080})
        self.assertEqual(observed.origin, "memory")

    def test_the_route_is_composed_of_small_steps(self):
        heap = Heap("writing")
        heap.add(ToWrite({"a": [1, "x"], "b": None}, "memory"), "request")
        out = compose(Observation, heap, budget=Budget(calls=512))
        route = [e["capability"] for e in out.trace.events
                 if e["kind"] == "call"]
        self.assertGreater(len(set(route)), 5)
        self.assertIn("start_emit", route)
        self.assertIn("seal", route)


class CanonicalObservationTest(unittest.TestCase):
    def test_canonical_output_pins_key_order(self):
        with no_trusted_json():
            observed = composed_write({"b": 1, "a": {"z": 0, "y": 1}},
                                      canonical=True)
        self.assertEqual(observed.text, '{"a":{"y":1,"z":0},"b":1}')

    def test_noncanonical_differs_only_semantically(self):
        with no_trusted_json():
            one = composed_write({"b": 1, "a": 2})
            two = composed_write({"b": 1, "a": 2}, canonical=True)
        self.assertTrue(_equivalent(trusted.loads(one.text),
                                    trusted.loads(two.text)))


class WriterRefusalTest(unittest.TestCase):
    """Ambiguous, partial, unknown, unsupported or non-finite values never
    become valid-looking JSON."""

    def test_unsupported_values_leave_no_applicable_interaction(self):
        for bad in (float("nan"), float("inf"), -float("inf"),
                    {1: "int key"}, {"a", "set"}, object(),
                    FieldAsk("an artifact, not a value"),
                    {"nested": [float("nan")]}):
            with self.subTest(bad=bad):
                with self.assertRaises(Missing):
                    composed_write(bad, calls=64)


class TypeSensitiveEquivalenceTest(unittest.TestCase):
    """Host-language quirks must not leak into semantic comparison."""

    def test_booleans_are_not_numbers(self):
        self.assertFalse(_equivalent(True, 1))
        self.assertFalse(_equivalent(0, False))
        self.assertTrue(_equivalent(True, True))

    def test_null_is_a_known_value_distinct_from_absence(self):
        self.assertTrue(_equivalent(None, None))
        self.assertFalse(_equivalent(None, 0))
        self.assertFalse(_equivalent({"a": None}, {}))

    def test_array_order_is_significant(self):
        self.assertFalse(_equivalent([1, 2], [2, 1]))
        self.assertFalse(_equivalent([1], [1, 1]))

    def test_object_key_order_is_not_significant(self):
        self.assertTrue(_equivalent({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(_equivalent({"a": 1}, {"a": 1, "b": 2}))

    def test_numeric_spelling_is_not_significant(self):
        self.assertTrue(_equivalent(1, 1.0))
        self.assertTrue(_equivalent(-250.0, -2.5e2))


if __name__ == "__main__":
    unittest.main()
