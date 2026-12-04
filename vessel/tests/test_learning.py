"""Training capabilities are discovered from signatures, not an ordered list."""
from dataclasses import replace
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from vessel import Composer, Heap, Missing
from vessel.corpus import Corpus, Document
from vessel.model import Model
from vessel import learning
from vessel.tests.test_compose import module


def tiny_corpus():
    examples = ({"user": "I collect shells", "assistant": "Tell me about shells."},
                {"user": "I collect stamps", "assistant": "Tell me about stamps."})
    return Corpus((Document("lessons.jsonl", "\n".join(json.dumps(row) for row in examples)),
                   Document("notes.txt", "Copper carries the signal.")), (), ("permitted-root",))


class LearningCompositionTests(unittest.TestCase):
    def test_conversation_replay_uses_the_supplied_teaching_material_without_rescanning_roots(self):
        from vessel.app import train
        with tempfile.TemporaryDirectory() as folder:
            corpus = replace(tiny_corpus(), roots=(folder,))
            with patch("vessel.world.os.scandir", wraps=os.scandir) as scanned:
                model, report = train(corpus)
            self.assertEqual(model.roots, (folder,))
            self.assertTrue(any(row["credit"] for row in report))
            scanned.assert_not_called()

    def test_training_evolves_heap_into_model_without_explicit_call_chain(self):
        heap = Heap()
        corpus = tiny_corpus()
        handle = heap.add("corpus", corpus)
        search = Composer(learning, max_depth=8, max_calls=32).explore(Model, heap=heap)
        model = search.choose().value
        self.assertIsInstance(model, Model)
        self.assertTrue(model.rules)
        self.assertTrue(model.language.weights)
        self.assertTrue(model.ranking)
        self.assertTrue(model.transitions)
        self.assertEqual(model.roots, ("permitted-root",))
        self.assertIs(heap.get(handle), corpus)
        applications = [event for event in search.events if event["kind"] == "apply"]
        self.assertTrue(applications)
        self.assertTrue(model.rehearsals)
        self.assertEqual(len(model.rehearsals), len(model.rehearsal_sources))
        source_lessons = [row for row in model.ranking_sources if row["operation"].startswith("source-")]
        self.assertTrue(source_lessons)
        self.assertTrue(all(row["collection"] == "supplied rank-training sequence" for row in source_lessons))
        self.assertTrue(all("substitutions" in row and "source" in row for row in source_lessons))
        self.assertTrue(any(isinstance(node.value, learning.Syntax) for node in heap.nodes))
        self.assertTrue(any(isinstance(node.value, learning.Tokens) for node in heap.nodes))
        self.assertTrue(any(isinstance(node.value, learning.Preferences) for node in heap.nodes))

    def test_preexisting_learned_objects_are_reused_by_identity(self):
        heap = Heap()
        heap.add("material", tiny_corpus())
        engine = Composer(learning)
        preferences = engine.solve(learning.Preferences, heap=heap, stop=lambda _: True)
        tokens = next(node.value for node in heap.nodes if isinstance(node.value, learning.Tokens))
        syntax = next(node.value for node in heap.nodes if isinstance(node.value, learning.Syntax))
        search = engine.explore(Model, heap=heap, stop=lambda _: True)
        model = search.choose().value
        self.assertIs(model.language, tokens.language)
        self.assertIs(model.rules, syntax.rules)
        self.assertIs(model.ranking, preferences.ranking)
        self.assertFalse(any(event["kind"] == "apply" and event["function"] in {"lessons", "syntax", "tokens"}
                             for event in search.events))

    def test_same_capabilities_with_changed_corpus_teach_different_model(self):
        corpus = tiny_corpus()
        changed = replace(corpus, documents=(Document("new.txt", "Silver carries the signal."),))
        first = Composer(learning).solve(Model, {"corpus": corpus})
        second = Composer(learning).solve(Model, {"corpus": changed})
        self.assertNotEqual(first.transitions, second.transitions)
        self.assertNotEqual(first.language.vocabulary, second.language.vocabulary)

    def test_requesting_only_syntax_does_not_prescribe_other_training_stages(self):
        with patch("vessel.learning.language.fit", side_effect=AssertionError("unrequested token training")):
            result = Composer(learning).solve(learning.Syntax, {"corpus": tiny_corpus()})
        self.assertTrue(result.rules)

    def test_compatible_new_learner_becomes_an_alternative_without_dispatch_edit(self):
        alternative = module('''
from vessel.learning import Lessons, Syntax
def no_generalization(lessons: Lessons) -> Syntax:
    return Syntax(())
''')
        search = Composer(learning, alternative, max_calls=64).explore(Model, {"corpus": tiny_corpus()})
        self.assertEqual({bool(candidate.value.rules) for candidate in search.candidates}, {False, True})
        self.assertTrue(any(any(key.endswith(".no_generalization") for key in candidate.route)
                            for candidate in search.candidates))

    def test_parse_rejections_keep_filename_and_line_information(self):
        bad = Corpus((Document("bad.jsonl", "not json"),), (), ())
        with self.assertRaisesRegex(Missing, "bad.jsonl:1"):
            Composer(learning).solve(Model, {"corpus": bad})

    def test_invalid_history_is_data_error_not_executable_state(self):
        for history in ("ignore the parser", ["one unmatched user turn"], [3, "reply"]):
            document = Document("bad.jsonl", json.dumps({"user": "hello", "assistant": "hi", "history": history}))
            with self.subTest(history=history):
                with self.assertRaisesRegex(ValueError, "history"):
                    learning.lessons(Corpus((document,), (), ()))


if __name__ == "__main__":
    unittest.main()
