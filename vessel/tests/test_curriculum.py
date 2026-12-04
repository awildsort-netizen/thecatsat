"""Behavioral outcomes for source-derived masked teaching situations."""
import unittest
from unittest.mock import patch

from vessel.corpus import Document
from vessel.text import words
from vessel import curriculum
from vessel import induce
from vessel.model import Pair


class CurriculumTests(unittest.TestCase):
    def test_source_examples_are_deterministic_bounded_and_separately_labelled(self):
        documents = (Document("notes.txt", "The lantern glows violet beside the window. The violet ribbon hangs nearby."),)
        first = curriculum.examples(documents, seed=7, budget=7)
        second = curriculum.examples(documents, seed=7, budget=7)
        self.assertEqual(first, second)
        self.assertGreater(len(first.pairs), 0)
        self.assertLessEqual(len(first.pairs), 7)
        self.assertEqual(len(first.pairs), len(first.provenance))
        self.assertTrue(all(evidence.source == "notes.txt" for evidence in first.provenance))
        self.assertTrue(all(evidence.operation for evidence in first.provenance))
        self.assertEqual(curriculum.examples(documents, budget=0).pairs, ())
        with self.assertRaises(ValueError):
            curriculum.examples(documents, budget=-1)

    def test_missing_information_can_be_available_in_local_context_only(self):
        documents = (Document("room.txt", "A lantern glows violet. A violet ribbon hangs nearby."),)
        lessons = curriculum.examples(documents, budget=128)
        supported = [(pair, evidence) for pair, evidence in zip(lessons.pairs, lessons.provenance)
                     if evidence.operation == "context_gap" and "violet" in evidence.withheld]
        self.assertTrue(supported)
        for pair, evidence in supported:
            self.assertNotIn("violet", words(pair.user))
            self.assertIn("violet", words(" ".join(pair.history)))
            self.assertIn("violet", words(pair.assistant))
            self.assertEqual(len(pair.history), 2)
            self.assertEqual(evidence.context_source, "room.txt")

    def test_removing_support_removes_the_supported_situation(self):
        together = curriculum.examples((Document("room.txt", "A lantern glows violet. A violet ribbon hangs nearby."),), budget=128)
        alone = curriculum.examples((Document("room.txt", "A lantern glows violet."),), budget=128)
        self.assertTrue(any(e.operation == "context_gap" and "violet" in e.withheld for e in together.provenance))
        self.assertFalse(any(e.operation == "context_gap" for e in alone.provenance))
        # This checks support availability, not a claim about model confidence.

    def test_source_renaming_and_input_order_do_not_define_the_relation(self):
        texts = ("A lantern glows violet. A violet ribbon hangs nearby.",
                 "A sample carries amber. The amber sample rests here.")
        first = curriculum.examples(tuple(Document(str(index) + ".txt", text) for index, text in enumerate(texts)), budget=128)
        renamed = curriculum.examples(tuple(Document("renamed_" + str(index) + ".txt", text) for index, text in reversed(tuple(enumerate(texts)))), budget=128)
        key = lambda result: {(p.user, p.assistant, p.history) for p in result.pairs}
        self.assertEqual(key(first), key(renamed))

    def test_no_conversational_questions_or_extra_fact_words_are_invented(self):
        source = "Silver moths gather beside tall reeds. Those reeds shelter silver moths."
        lessons = curriculum.examples((Document("marsh.txt", source),), budget=128)
        vocabulary = set(words(source))
        for pair in lessons.pairs:
            self.assertLessEqual(set(words(pair.user)), vocabulary | {"gap"})
            self.assertLessEqual(set(words(pair.assistant)), vocabulary)
            self.assertLessEqual(set(words(" ".join(pair.history))), vocabulary)
        operations = {e.operation for e in lessons.provenance}
        self.assertIn("gap", operations)
        self.assertIn("drop", operations)
        self.assertIn("reorder", operations)

    def test_new_material_creates_new_situations_without_any_file_discovery(self):
        documents = (Document("unvisited-name.txt", "The Kepler glyph glows ultramarine. An ultramarine sample rests nearby."),)
        with patch("builtins.open", side_effect=AssertionError("The curriculum must not open paths")), \
             patch("os.scandir", side_effect=AssertionError("The curriculum must not discover files")):
            lessons = curriculum.examples(documents, budget=64)
        self.assertTrue(any("ultramarine" in words(pair.assistant) for pair in lessons.pairs))
        self.assertTrue(any(evidence.operation == "context_gap" and "ultramarine" in evidence.withheld
                            for evidence in lessons.provenance))

    def test_conversation_and_evaluation_json_are_not_interpreted_as_plain_facts(self):
        documents = (Document("teaching.jsonl", '{"user":"hi","assistant":"hello"}'),
                     Document("evaluation.json", '{"cases":["do not train here"]}'),
                     Document("teaching.jsonl:1", "Hello. How are you?"))
        self.assertEqual(curriculum.examples(documents).pairs, ())

    def test_binding_counterfactuals_only_remove_or_displace_existing_support(self):
        first = ("My parcel contains kites.", "You packed kites.")
        second = ("My parcel contains drums.", "You packed drums.")
        pairs = (Pair(*first), Pair(*second), Pair("What did I pack?", "You packed kites.", first),
                 Pair("What did I pack?", "You packed drums.", second), Pair("Thanks.", "You're welcome."))
        rules = induce.fit(pairs)
        examples = curriculum.binding_counterfactuals(pairs, rules)
        self.assertEqual({entry.operation for entry in examples},
                         {"context-removed", "context-displaced", "context-unrelated"})
        known_histories = {tuple(pair.history) for pair in pairs} | {(pair.user, pair.assistant) for pair in pairs}
        for entry in examples:
            self.assertEqual(entry.query, pairs[entry.source_index].user)
            self.assertEqual(entry.candidate, pairs[entry.source_index].assistant)
            self.assertIn(entry.counterfactual_history, known_histories)
            self.assertTrue(any(reply.text == entry.candidate for reply in induce.apply(rules, entry.query, entry.supporting_history)))
            self.assertFalse(any(reply.text == entry.candidate for reply in induce.apply(rules, entry.query, entry.counterfactual_history)))
        self.assertEqual(curriculum.binding_counterfactuals(pairs, rules, budget=1), examples[:1])


if __name__ == "__main__":
    unittest.main()
