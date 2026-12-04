"""Recognition outcomes from byte evidence, independent of names or suffixes."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from vessel import recognize


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = recognize.teaching_examples()
        cls.recognizer = recognize.fit(cls.examples, seed=7)

    def test_unfamiliar_extensionless_multilingual_text_is_recognized(self):
        for text in ("An unfamiliar observatory records amber comets.\n",
                     "La lumière éclaire le jardin. 東京の庭には花が咲く。\n",
                     "def unfamiliar(value):\n    return value + 17\n"):
            with self.subTest(text=text):
                result = recognize.recognize(text.encode(), self.recognizer)
                self.assertTrue(result.is_text)
                self.assertEqual(result.encoding, "utf-8")
                self.assertGreater(result.probability, .5)

    def test_same_possible_name_cannot_make_binary_bytes_text(self):
        # No name is supplied to either call; only the object's content changes.
        prose = recognize.recognize(b"A readable record of changing seasons.\n", self.recognizer)
        binary = recognize.recognize(bytes(range(256)) * 8, self.recognizer)
        self.assertTrue(prose.is_text)
        self.assertFalse(binary.is_text)
        self.assertGreater(prose.probability, binary.probability)

    def test_utf16_is_an_interpretation_supported_by_examples(self):
        data = "A new note mentions violet clouds.\n".encode("utf-16")
        result = recognize.recognize(data, self.recognizer)
        self.assertTrue(result.is_text)
        self.assertEqual(result.encoding, "utf-16")
        self.assertTrue(any(component.name == "bom" for component in result.components))
        binary = recognize.recognize(b"\xff\xfe" + b"\x00" * 200, self.recognizer)
        self.assertFalse(binary.is_text)

    def test_only_the_bounded_prefix_contributes_measurements(self):
        prefix = b"A short but readable line of text.\n" * 4
        poisoned = prefix + b"\x00" * 1000000
        small = recognize.recognize(prefix, self.recognizer, limit=64)
        large = recognize.recognize(poisoned, self.recognizer, limit=64)
        self.assertEqual(small.probability, large.probability)
        self.assertEqual(small.components, large.components)
        self.assertEqual(large.sample_bytes, 64)
        self.assertTrue(large.truncated)

        class HugeBytes(bytes):
            def __len__(self):
                return 2 ** 31

            def __iter__(self):
                raise AssertionError("Do not iterate the whole object")

        huge = recognize.recognize(HugeBytes(prefix), self.recognizer, limit=64)
        self.assertEqual(huge.sample_bytes, 64)
        self.assertTrue(huge.truncated)
        self.assertEqual(huge.probability, small.probability)

    def test_bad_codec_bytes_and_partial_codepoints_remain_bounded(self):
        for data in (b"\xff", b"\xf0\x9f", b"\xff\xfe\x01", b"hello\xffworld"):
            result = recognize.recognize(data, self.recognizer, limit=64)
            self.assertTrue(math.isfinite(result.probability))
            self.assertGreaterEqual(result.probability, 0.)
            self.assertLessEqual(result.probability, 1.)
            self.assertLessEqual(result.sample_bytes, 64)
        for limit in (0, -1, 1000000):
            with self.assertRaises(ValueError):
                recognize.recognize(b"example", self.recognizer, limit=limit)

    def test_teaching_labels_change_the_model_instead_of_a_fixed_text_rule(self):
        data = b"A previously unseen little sentence about a lantern.\n"
        original = recognize.recognize(data, self.recognizer).probability
        flipped = recognize.fit(tuple(replace(example, text=not example.text) for example in self.examples), seed=7)
        counterfactual = recognize.recognize(data, flipped).probability
        self.assertGreater(original-counterfactual, .3)
        self.assertNotEqual(self.recognizer.weights, flipped.weights)

    def test_additional_examples_can_shift_fit_on_the_same_bytes(self):
        data = b"A previously unseen little sentence about a lantern.\n"
        before = recognize.recognize(data, self.recognizer).probability
        amended = recognize.fit(self.examples + (recognize.TextExample(data, False),) * 12, seed=7)
        after = recognize.recognize(data, amended).probability
        self.assertLess(after, before-.1)

    def test_score_components_explain_probability_and_execution_never_opens_paths(self):
        with patch("builtins.open", side_effect=AssertionError("No file access")), \
             patch("os.scandir", side_effect=AssertionError("No directory access")):
            result = recognize.recognize(b"The sample is ordinary UTF-8 prose.\n", self.recognizer)
        logit = sum(component.contribution for component in result.components)
        probability = 1 / (1 + math.exp(-logit))
        self.assertAlmostEqual(result.probability, probability)
        self.assertTrue(all(math.isclose(c.contribution, c.value*c.weight) for c in result.components))
        self.assertEqual(recognize.fit(self.examples, seed=7), self.recognizer)


if __name__ == "__main__":
    unittest.main()
