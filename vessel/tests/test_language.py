"""Controlled learning checks; these development tests are not held-out evidence."""
import json
import unittest

from vessel import language
from vessel.app import answer, train
from vessel.corpus import Corpus, Document
from vessel.model import Pair
from vessel.flow import combine


class ConditionalLanguageTests(unittest.TestCase):
    def test_combining_overlapping_units_does_not_repeat_a_sentence(self):
        first = Document("first", "One observation. A useful question?")
        second = Document("second", "A useful question?")
        self.assertEqual(combine(first, second).text, "One observation. A useful question?")
    def test_copying_lessons_keep_a_nonzero_stopping_probability(self):
        model = language.fit((Pair("amber", "amber"),))
        distribution = model.distribution(("<s>", "amber"), "amber")
        self.assertGreater(distribution["</s>"], 0)
        self.assertLess(model.copy_rate, 1)
    def lessons(self):
        return (Pair("Please check the amber channel", "Copper signal."),
                Pair("Could you inspect amber status", "Copper signal."),
                Pair("Please check the violet channel", "Silver signal."),
                Pair("Could you inspect violet status", "Silver signal."))

    def test_unseen_input_word_order_conditions_token_prediction(self):
        model = language.fit(self.lessons())
        amber = model.distribution(("<s>",), "Inspect amber channel please")
        violet = model.distribution(("<s>",), "Inspect violet channel please")
        self.assertGreater(amber["copper"], amber["silver"])
        self.assertGreater(violet["silver"], violet["copper"])
        self.assertAlmostEqual(sum(amber.values()), 1., places=10)
        # The vocabulary and output fluency alone do not specify the mapping.
        self.assertGreater(model.likelihood("Copper signal.", "Inspect amber channel please"),
                           model.likelihood("Silver signal.", "Inspect amber channel please"))

    def test_counterfactual_pairing_reverses_unseen_prediction(self):
        pairs = self.lessons()
        swapped = tuple(Pair(p.user, "Silver signal." if p.assistant == "Copper signal." else "Copper signal.")
                        for p in pairs)
        ordinary, counterfactual = language.fit(pairs), language.fit(swapped)
        prompt = "Inspect amber channel please"
        before = ordinary.distribution(("<s>",), prompt)
        after = counterfactual.distribution(("<s>",), prompt)
        self.assertGreater(before["copper"], before["silver"])
        self.assertGreater(after["silver"], after["copper"])
        self.assertEqual(ordinary.vocabulary, counterfactual.vocabulary)

    def test_history_conditioning_changes_same_current_prompt(self):
        pairs = (Pair("Continue please", "Copper signal.", ("I chose amber", "Okay.")),
                 Pair("Continue please", "Silver signal.", ("I chose violet", "Okay.")))
        model = language.fit(pairs)
        amber = model.distribution(("<s>",), "Please continue", ("For now I chose amber", "Okay."))
        violet = model.distribution(("<s>",), "Please continue", ("For now I chose violet", "Okay."))
        self.assertGreater(amber["copper"], amber["silver"])
        self.assertGreater(violet["silver"], violet["copper"])

    def test_learning_and_json_roundtrip_are_deterministic(self):
        first, second = language.fit(self.lessons()), language.fit(self.lessons())
        self.assertEqual(first, second)
        restored = language.decode(json.loads(json.dumps(language.encode(first))))
        self.assertEqual(first, restored)
        self.assertEqual(first.distribution(("<s>",), "amber"), restored.distribution(("<s>",), "amber"))

    def test_composer_selects_learned_novel_binding_over_copied_reply(self):
        pairs = (Pair("I collect shells", "Tell me about shells."),
                 Pair("I collect stamps", "Tell me about stamps."),
                 Pair("What is the weather today?", "I do not know the weather."))
        rows = "\n".join(json.dumps({"user": p.user, "assistant": p.assistant}) for p in pairs)
        model, _ = train(Corpus((Document("lessons.jsonl", rows),), (), ()))
        search = answer(model, "I collect tessellations")
        selected = search.choose()
        self.assertEqual(selected.value, "Tell me about tessellations.")
        self.assertNotIn(selected.value, {p.assistant for p in pairs})
        self.assertTrue(any(key.endswith(".realize") for key in selected.route))
        self.assertTrue(any(c.value == "Tell me about stamps." or c.value == "Tell me about shells."
                            for c in search.candidates))


if __name__ == "__main__":
    unittest.main()
