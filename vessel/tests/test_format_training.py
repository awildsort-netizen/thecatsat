"""Learned format conventions enter the ordinary training/heap path."""
import json
from pathlib import Path
import tempfile
import unittest

from vessel import Composer, Heap, learning, formatlearn, formatflow
from vessel.app import train
from vessel.corpus import Corpus, Document
from vessel.model import Model, load, save
from vessel.tests.test_formatlearn import FIRST, SECOND, teaching, write


def corpus(with_formats=True):
    dialogue = Document("dialogue.jsonl", '\n'.join(json.dumps(row) for row in (
        {"user": "I collect shells", "assistant": "Tell me about shells."},
        {"user": "I collect stamps", "assistant": "Tell me about stamps."})))
    rows = Document("format.jsonl", '\n'.join(json.dumps({"source": example.source, "value": example.value})
                                                 for example in teaching(FIRST)))
    return Corpus((dialogue, rows) if with_formats else (dialogue,), (), ())


class FormatTrainingTests(unittest.TestCase):
    def test_metadata_is_separate_from_conversation_and_language_material(self):
        lessons = learning.lessons(corpus())
        self.assertEqual(len(lessons.pairs), 2)
        self.assertEqual(len(lessons.formats), 16)
        self.assertEqual(len(lessons.format_sources), 16)
        self.assertEqual(len(lessons.documents), 2)
        self.assertTrue(all(document.path.startswith("dialogue.jsonl:") for document in lessons.documents))

    def test_ordinary_training_snapshot_and_heap_supply_learned_grammar(self):
        model, _ = train(corpus())
        self.assertIsInstance(model.grammar, formatlearn.Grammar)
        self.assertEqual(len(model.grammar_sources), 16)
        self.assertEqual(len(model.pairs), 2)
        self.assertNotIn("oak", model.language.vocabulary)
        self.assertNotIn("fir", model.language.vocabulary)
        projections = [row for row in model.ranking_sources if row["collection"] == "supplied format-teaching sequence"]
        self.assertTrue(projections)
        self.assertTrue(all(row["operation"].startswith("native-projection-") for row in projections))
        self.assertTrue(all(row["path"] == "format.jsonl" for row in model.grammar_sources))
        self.assertEqual({row["line"] for row in model.grammar_sources}, set(range(1, 17)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            save(model, path)
            restored = load(path)
        self.assertEqual(restored, model)
        expected = {"new": [11, {"open": False}], "label": "new sky", "missing": None}
        source = write(expected, FIRST)
        heap = Heap()
        heap.add("a_learned_body_of_material", restored)
        search = Composer(formatflow, width=1, horizon=16, max_depth=4*len(source)+16,
                          max_calls=80*len(source)+128).explore(formatflow.Native,
                          {"state": formatflow.State(source)}, heap=heap, stop=lambda _: True)
        self.assertEqual(search.choose().value.value, expected)
        grammars = [node.value for node in heap.nodes if node.active and isinstance(node.value, formatlearn.Grammar)]
        self.assertTrue(grammars)
        self.assertTrue(all(grammar is restored.grammar for grammar in grammars))

    def test_missing_lessons_produce_an_empty_typed_stage_without_a_default_race(self):
        search = Composer(learning).explore(Model, {"corpus": corpus(False)}, stop=lambda _: True)
        model = search.choose().value
        self.assertIsNone(model.grammar)
        self.assertEqual(model.grammar_sources, ())
        stages = [node.value for node in search.nodes if isinstance(node.value, learning.Formats)]
        self.assertTrue(stages)
        self.assertTrue(all(stage.grammar is None for stage in stages))

    def test_mixed_or_incomplete_metadata_fails_clearly(self):
        for row in ({"source": "text", "value": "text", "user": "hi", "assistant": "hello"},
                    {"source": "text"}, {"source": 3, "value": 3}):
            with self.subTest(row=row):
                bad = Corpus((Document("bad.jsonl", json.dumps(row)),), (), ())
                with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
                    learning.lessons(bad)

    def test_changing_metadata_changes_conventions_without_a_format_default(self):
        original = corpus()
        rows = Document("another-name.jsonl", '\n'.join(json.dumps({"source": example.source, "value": example.value})
                                                  for example in teaching(SECOND)))
        changed = Corpus((original.documents[0], rows), (), ())
        first = Composer(learning).solve(Model, {"corpus": original}, stop=lambda _: True)
        second = Composer(learning).solve(Model, {"corpus": changed}, stop=lambda _: True)
        self.assertNotEqual(first.grammar, second.grammar)
        value = {"unseen": [17, {"below": None}], "flag": False}
        self.assertEqual(formatlearn.read(write(value, SECOND), second.grammar), value)
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.read(write(value, FIRST), second.grammar)

    def test_decode_rejects_unsafe_or_ambiguous_convention_data(self):
        grammar = formatlearn.fit(teaching(FIRST))
        data = formatlearn.encode(grammar)
        self.assertEqual(formatlearn.decode(json.loads(json.dumps(data))), grammar)
        bad = json.loads(json.dumps(data))
        bad["mapping"]["prefix"] = bad["sequence"]["prefix"]
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.decode(bad)
        bad = json.loads(json.dumps(data))
        bad["literals"][0]["value"] = {"not": "a native literal"}
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.decode(bad)


if __name__ == "__main__":
    unittest.main()
