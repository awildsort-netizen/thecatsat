import json as trusted
import random
import unittest

from vessel import Budget, Heap, Missing, compose
from vessel.json.read import Json
from vessel.json.seam import (Chunk, FieldAsk, Found, Fragment, Seam, _boundary,
                             _pairs, abut, finish_fragment, glue_seam, pluck,
                             survey_chunk)

DOCUMENTS = [
    '{"a": 1}',
    '[1, -2.5e2, 0, "three", null, false]',
    '{"server": {"host": "harbor", "port": 8080, "tls": true}}',
    '{"escaped": "a\\"b\\\\c\\nd\\u00e9"}',
    '{"brace": "x}y][z{", "k": [1]}',
    '  {\n "spaced" :\t[ 1 ,  2 ]\n}  ',
    '"just a string"',
    '[[["deep"]], {}, []]',
    'true',
    '-12.5e-3',
]

MALFORMED = ['{"a": }', "[1, 2,]", '{"a": 1} trailing', "{'single'}",
             '"unterminated', '[1, 2', '1 2', '{"a" 1}', '}', '[}',
             '{"a": truf}']


def glue(left: Fragment | None, right: Fragment | None) -> Fragment | None:
    if left is None or right is None:
        return None
    seam = abut(left, right)
    return glue_seam(seam) if seam else None


def read_chunked(text: str, cuts) -> Json | None:
    """Join left to right through the ordinary seam functions."""
    fragments = [survey_chunk(c) for c in Chunk.split(text, cuts, "t")]
    whole = fragments[0] if fragments else None
    for part in fragments[1:]:
        whole = glue(whole, part)
    return finish_fragment(whole) if whole is not None else None


class ChunkInvarianceTest(unittest.TestCase):
    """For any complete document, chunk boundaries must not change the
    value — including cuts inside strings, escapes, numbers and literals."""

    def test_every_single_split_position(self):
        for text in DOCUMENTS:
            want = trusted.loads(text)
            for at in range(1, len(text)):
                with self.subTest(text=text, at=at):
                    got = read_chunked(text, [at])
                    self.assertIsNotNone(got)
                    self.assertEqual(got.value, want)
                    self.assertIsInstance(got.value, type(want))

    def test_random_multiway_chunkings(self):
        rng = random.Random(7)
        for text in DOCUMENTS:
            want = trusted.loads(text)
            for _ in range(20):
                cuts = rng.sample(range(1, len(text)),
                                  min(len(text) - 1, rng.randint(1, 6)))
                with self.subTest(text=text, cuts=sorted(cuts)):
                    got = read_chunked(text, cuts)
                    self.assertEqual(got.value, want)

    def test_compatible_joins_associate(self):
        text = '{"server": {"host": "harbor", "port": 8080}, "retries": 3}'
        rng = random.Random(11)
        for _ in range(25):
            cuts = sorted(rng.sample(range(1, len(text)), 3))
            a, b, c, d = [survey_chunk(x) for x in Chunk.split(text, cuts, "t")]
            left_first = glue(glue(glue(a, b), c), d)
            right_first = glue(a, glue(b, glue(c, d)))
            middle_out = glue(glue(a, b), glue(c, d))
            with self.subTest(cuts=cuts):
                self.assertEqual(left_first, right_first)
                self.assertEqual(left_first, middle_out)
                self.assertEqual(finish_fragment(left_first).value,
                                 trusted.loads(text))

    def test_an_empty_chunk_changes_nothing(self):
        text = '{"n": 1234}'
        for at in range(1, len(text)):
            whole = glue(glue(survey_chunk(Chunk(text[:at], 0, len(text), "t")),
                              survey_chunk(Chunk("", at, len(text), "t"))),
                         survey_chunk(Chunk(text[at:], at, len(text), "t")))
            with self.subTest(at=at):
                self.assertEqual(finish_fragment(whole).value,
                                 trusted.loads(text))

    def test_globally_malformed_fails_under_every_chunking(self):
        for text in MALFORMED:
            for at in range(1, len(text)):
                with self.subTest(text=text, at=at):
                    self.assertIsNone(read_chunked(text, [at]))

    def test_binary_ground_is_not_surveyable_at_the_document_start(self):
        self.assertIsNone(survey_chunk(Chunk("\x00{}", 0, 3, "b")))


class HonestBoundariesTest(unittest.TestCase):
    """Locally incomplete information stays partial or ambiguous: no parent
    is invented, unknown never becomes null, hypotheses stay explicit."""

    def test_unexplained_closers_become_outward_boundary_information(self):
        fragment = survey_chunk(Chunk('": 1}, {"b": 2}]', 10, 60, "t"))
        reading = next(r for r in fragment.readings
                       if r.hypothesis == "string")
        values, closers, opens = _boundary(reading.tokens)
        self.assertEqual([v for v, _, _ in values], [1, {"b": 2}])
        self.assertEqual([c for c, _ in closers], ["}", "]"])
        self.assertEqual(opens, ())
        self.assertIn(("b", 2), [(k, v) for k, v, _, _
                                 in _pairs(reading.tokens)])

    def test_lexical_hypotheses_are_kept_until_evidence_decides(self):
        # A '}' mid-chunk may be structure, or content of a string that
        # began earlier; both readings survive until a glue decides.
        fragment = survey_chunk(Chunk('}, 42, ', 20, 60, "t"))
        self.assertGreater(len(fragment.readings), 1)
        hypotheses = {r.hypothesis for r in fragment.readings}
        self.assertIn("outside", hypotheses)
        self.assertIn("string", hypotheses)

    def test_source_evidence_overrides_any_scoring(self):
        # Under "outside", a bare word run is impossible; only the in-string
        # readings survive. No ordering of hypotheses can revive it.
        fragment = survey_chunk(Chunk('": 1}, {"b": 2}]', 10, 60, "t"))
        self.assertNotIn("outside", {r.hypothesis for r in fragment.readings})

    def test_a_seam_is_an_explicit_artifact(self):
        text = '{"a": "spl it"}'
        left = survey_chunk(Chunk(text[:9], 0, len(text), "t"))
        right = survey_chunk(Chunk(text[9:], 9, len(text), "t"))
        seam = abut(left, right)
        self.assertIsInstance(seam, Seam)
        self.assertEqual(seam.at, 9)
        self.assertIn("outside", seam.states)
        self.assertIsNone(abut(right, left))     # adjacency is directional

    def test_fragments_of_different_documents_do_not_meet(self):
        a = survey_chunk(Chunk("[1, ", 0, 8, "one"))
        b = survey_chunk(Chunk("2, 3]", 4, 9, "two"))
        self.assertIsNone(abut(a, b))


class DemandDrivenTest(unittest.TestCase):
    """Completeness is the consumer's requirement: a local consumer uses a
    suitable fragment directly; a complete root still demands full gluing."""

    TEXT = '{"server": {"host": "harbor", "port": 8080}, "retries": 3}'

    def test_a_lone_fragment_answers_a_local_field_request(self):
        heap = Heap("local")
        heap.add(Chunk(self.TEXT[:44], 0, len(self.TEXT), "conf.json"),
                 "chunk")
        heap.add(FieldAsk("port"), "ask")
        out = compose(Found, heap, budget=Budget(calls=256))
        self.assertEqual(out.value.value, 8080)
        self.assertEqual(out.value.origin, "conf.json")
        self.assertFalse(out.value.assumed)   # a document-start chunk is sure

    def test_the_same_lone_fragment_cannot_satisfy_a_complete_root(self):
        heap = Heap("local")
        heap.add(Chunk(self.TEXT[:44], 0, len(self.TEXT), "conf.json"),
                 "chunk")
        with self.assertRaises(Missing):
            compose(Json, heap, budget=Budget(calls=256))

    def test_a_field_not_locally_complete_is_not_invented(self):
        fragment = survey_chunk(Chunk(self.TEXT[:50], 0, len(self.TEXT), "t"))
        self.assertIsNone(pluck(fragment, FieldAsk("retries")))
        self.assertIsNone(pluck(fragment, FieldAsk("absent")))


class ComposedChunkReadingTest(unittest.TestCase):
    """The composer discovers the chunk route: survey, seam, glue, finish."""

    def test_chunks_on_the_heap_become_the_complete_value(self):
        text = '{"a": [1, 2], "b": {"c": true}}'
        heap = Heap("chunked")
        for chunk in Chunk.split(text, [9, 21], "data.json"):
            heap.add(chunk, "chunk")
        out = compose(Json, heap, budget=Budget(calls=768))
        self.assertEqual(out.value.value, trusted.loads(text))
        route = {e["capability"] for e in out.trace.events
                 if e["kind"] == "call"}
        self.assertIn("survey_chunk", route)
        self.assertIn("abut", route)
        self.assertIn("glue_seam", route)

    def test_malformed_chunks_leave_no_complete_reading(self):
        heap = Heap("chunked")
        for chunk in Chunk.split('{"a": [1, 2}', [6], "bad.json"):
            heap.add(chunk, "chunk")
        with self.assertRaises(Missing):
            compose(Json, heap, budget=Budget(calls=512))


if __name__ == "__main__":
    unittest.main()
