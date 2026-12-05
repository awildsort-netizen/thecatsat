import json as trusted
import tempfile
import unittest
from pathlib import Path

from vessel import Budget, Heap, Missing, compose
from vessel.json.read import Json, peek
from vessel.lang import Tokens
from vessel.learn import train
from vessel.machine import Machine
from vessel.world import Document, start_json, glean

SAMPLES = Path(__file__).parent.parent / "samples"

DOCUMENTS = [
    '{"server": {"host": "harbor", "port": 8080, "tls": true}}',
    '[1, -2.5e2, 0, "three", null, false]',
    '{"empty_list": [], "empty_map": {}, "nested": [[["deep"]]]}',
    '  {\n "spaced" :\t[ 1 ,  2 ]\n}  ',
    '"just a string"',
    '{"escaped": "a\\"b\\\\c\\nd\\u00e9"}',
]


def read(text: str, budget: Budget | None = None) -> Json:
    heap = Heap("reading")
    heap.add(Document(text, "data.json"), "document")
    return compose(Json, heap, budget=budget or Budget(calls=512)).value


class ComposedParsingTest(unittest.TestCase):
    """The reader is not a parser object: small steps over an evolving Parse
    state, re-entered by the composer, agree with a reference parser."""

    def test_round_trips_match_the_reference(self):
        for text in DOCUMENTS:
            with self.subTest(text=text):
                self.assertEqual(read(text).value, trusted.loads(text))

    def test_locality_horizon_reads_nested_data(self):
        text = '{"beds": [{"name": "sage", "water": 2}], "active": true}'
        self.assertEqual(read(text, Budget(calls=512, locality=True)).value,
                         trusted.loads(text))

    def test_the_parse_loop_emerges_from_reentry(self):
        heap = Heap("reading")
        heap.add(Document('{"a": [1, 2], "b": {"c": true}}', "x.json"),
                 "document")
        out = compose(Json, heap, budget=Budget(calls=512))
        route = [e["capability"] for e in out.trace.events
                 if e["kind"] == "call" and e["capability"].startswith(
                     ("take_", "open_", "close_"))]
        self.assertGreater(len(route), 8)
        self.assertGreater(len(set(route)), 4)

    def test_malformed_text_leaves_no_applicable_interaction(self):
        for text in ('{"a": }', "[1, 2,]", '{"a": 1} trailing', "{'single'}",
                     '"unterminated'):
            with self.subTest(text=text):
                with self.assertRaises(Missing):
                    read(text, Budget(calls=200))


class GroundGatingTest(unittest.TestCase):
    """Each reader knows its ground: prose is not data, data is not prose."""

    def test_prose_is_not_data(self):
        prose = Document("Rosemary likes sun. It rains.", "notes.txt")
        self.assertIsNone(start_json(prose))

    def test_data_is_not_prose(self):
        data = Document('{"a": 1}', "a.json")
        self.assertIsNone(glean(data, Tokens(("a",), "prompt")))
        self.assertIsNotNone(start_json(data))

    def test_shape_counts_even_without_the_extension(self):
        shaped = Document('[1, 2, 3]', "mystery.txt")
        self.assertIsNotNone(start_json(shaped))


class PeekTest(unittest.TestCase):
    def test_leaves_face_the_prompt(self):
        parsed = Json({"server": {"port": 8080}, "flag": True,
                       "note": None}, "config.json")
        material = peek(parsed, Tokens(("port",), "prompt"))
        self.assertEqual(material.sentences, ("server port is 8080.",))
        self.assertEqual(material.origin, "config.json")
        flagged = peek(parsed, Tokens(("flag",), "prompt"))
        self.assertIn("flag is true.", flagged.sentences)
        self.assertIsNone(peek(parsed, Tokens(("quokka",), "prompt")))


class ChatOverJsonTest(unittest.TestCase):
    """Criterion 12 in data form: drop a JSON file into the world and ask."""

    @classmethod
    def setUpClass(cls):
        cls.model = train(SAMPLES)

    def test_unseen_config_is_read_through_the_medium(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(
                '{"server": {"host": "harbor", "port": 8080}, "retries": 3}')
            machine = Machine(self.model, (tmp,))
            reply, trace = machine.respond(machine.conversation(),
                                           "what port does the server use")
        self.assertIn("8080", reply)
        widened = [e for e in trace.events if e["kind"] == "neighborhood"]
        self.assertTrue(any("vessel.json.read" in e["modules"]
                            for e in widened),
                        "the Parse product should widen the neighborhood")

    def test_sample_world_json_answers(self):
        machine = Machine(self.model, (str(SAMPLES / "world"),))
        heap = machine.conversation()
        reply, _ = machine.respond(heap, "what water does thyme want")
        self.assertIn("sparse", reply.lower())
        follow_up, _ = machine.respond(heap, "is the garden frost safe")
        self.assertIn("false", follow_up.lower())

    def test_locality_horizon_answers_from_unseen_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(
                '{"server": {"host": "harbor", "port": 8080}}')
            machine = Machine(self.model, (tmp,))
            reply, _ = machine.respond(
                machine.conversation(), "what port does the server use",
                Budget(calls=640, patience=96, locality=True))
        self.assertIn("8080", reply)


if __name__ == "__main__":
    unittest.main()
