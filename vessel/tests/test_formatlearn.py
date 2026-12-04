"""Outcome tests for learned conventions, with no supplied JSON grammar."""
import ast
from pathlib import Path
import random
import tempfile
import unittest

from vessel import Composer
from vessel import formatlearn, formatflow, formatfile, world


FIRST = {"string": ('"', '"'), "integer": ("", ""), "sequence": ("[", ",", "]"),
         "mapping": ("{", ",", ":", "}"), "true": "true", "false": "false", "null": "null"}
SECOND = {"string": ("~", "~"), "integer": ("#", "!"), "sequence": ("<<", "|", ">>"),
          "mapping": ("(%", ";", "=>", "%)"), "true": "YES", "false": "NO", "null": "VOID"}


def write(value, convention):
    """Independent test-data producer; never imported by production."""
    if value is None:
        return convention["null"]
    if isinstance(value, bool):
        return convention["true" if value else "false"]
    if isinstance(value, str):
        opening, closing = convention["string"]
        return opening + value + closing
    if isinstance(value, int):
        opening, closing = convention["integer"]
        return opening + str(value) + closing
    if isinstance(value, list):
        opening, separator, closing = convention["sequence"]
        return opening + separator.join(write(item, convention) for item in value) + closing
    opening, separator, key_separator, closing = convention["mapping"]
    return opening + separator.join(write(key, convention) + key_separator + write(item, convention)
                                    for key, item in value.items()) + closing


def teaching(convention):
    # All containers are flat. None of the mixed nesting below is demonstrated.
    values = ["oak", "fir", "red sky", 7, -3, True, False, None,
              [], [7], [7, -3], ["oak", True, None],
              {}, {"oak": 7}, {"oak": 7, "fir": -3}, {"fir": False}]
    return tuple(formatlearn.FormatExample(write(value, convention), value) for value in values)


class FormatLearningTests(unittest.TestCase):
    def assert_native(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        self.assertEqual(actual, expected)
        if isinstance(expected, list):
            for left, right in zip(actual, expected):
                self.assert_native(left, right)
        if isinstance(expected, dict):
            for key in expected:
                self.assert_native(actual[key], expected[key])

    def test_shallow_examples_transfer_to_novel_mixed_nesting_and_values(self):
        grammar = formatlearn.fit(teaching(FIRST))
        held = [
            {"ridge": [11, {"fog": False}], "empty": [], "label": "new sky", "below": -19, "lost": None},
            [{"new": [True, None, {"temperature": -42}]}, "unseen", {}, []],
            {"deep": {"one": {"two": [{"leaf": "fresh value"}]}}, "count": 1007},
        ]
        for value in held:
            with self.subTest(value=value):
                self.assert_native(formatlearn.read(write(value, FIRST), grammar), value)

    def test_unchanged_code_learns_different_conventions_for_all_literals(self):
        grammar = formatlearn.fit(teaching(SECOND))
        value = {"ridge": [-11, {"fog": False, "lost": None}], "label": "new sky", "ready": True}
        self.assert_native(formatlearn.read(write(value, SECOND), grammar), value)
        self.assertEqual(grammar.sequence.separator, "|")
        self.assertEqual(grammar.mapping.key_separator, "=>")
        self.assertEqual(grammar.mapping.separator, ";")
        self.assertEqual(grammar.string.prefix, "~")
        self.assertEqual({literal.source for literal in grammar.literals}, {"YES", "NO", "VOID"})
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.read(write(value, FIRST), grammar)

    def test_changed_teaching_changes_the_grammar_with_fixed_code_and_values(self):
        first, second = formatlearn.fit(teaching(FIRST)), formatlearn.fit(teaching(SECOND))
        value = {"new key": [False, None, -81, "new value"]}
        self.assertNotEqual(first, second)
        self.assert_native(formatlearn.read(write(value, FIRST), first), value)
        self.assert_native(formatlearn.read(write(value, SECOND), second), value)
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.read(write(value, SECOND), first)

    def test_missing_separator_evidence_is_ambiguous_instead_of_defaulting(self):
        incomplete = tuple(example for example in teaching(FIRST)
                           if not isinstance(example.value, list) or len(example.value) < 2)
        with self.assertRaisesRegex(formatlearn.AmbiguousFormat, "sequence.*separator"):
            formatlearn.fit(incomplete)
        incomplete = tuple(example for example in teaching(FIRST)
                           if not isinstance(example.value, dict) or len(example.value) < 2)
        with self.assertRaisesRegex(formatlearn.AmbiguousFormat, "mapping.*separator"):
            formatlearn.fit(incomplete)

    def test_shuffled_source_value_pairs_fail_or_lose_transfer(self):
        original = teaching(FIRST)
        targets = [example.value for example in original]
        random.Random(41).shuffle(targets)
        shuffled = tuple(formatlearn.FormatExample(example.source, target) for example, target in zip(original, targets))
        try:
            grammar = formatlearn.fit(shuffled)
        except formatlearn.FormatError:
            return
        value = {"unseen": [17, None, False]}
        try:
            result = formatlearn.read(write(value, FIRST), grammar)
        except formatlearn.FormatError:
            return
        self.assertNotEqual(result, value)

    def test_ambiguous_literal_and_boundary_conventions_are_reported(self):
        for convention in (dict(FIRST, true="TOKEN", false="TOKENMORE"),
                           dict(FIRST, sequence=("[", "]", "]")),
                           dict(FIRST, true="7")):
            with self.subTest(convention=convention):
                with self.assertRaises(formatlearn.AmbiguousFormat):
                    formatlearn.fit(teaching(convention))

    def test_unsupported_integer_boundaries_are_rejected_at_fitting(self):
        for convention in (dict(SECOND, integer=("#", "0")),
                           dict(FIRST, sequence=("[", "0", "]"))):
            with self.subTest(convention=convention):
                with self.assertRaises(formatlearn.FormatError):
                    formatlearn.fit(teaching(convention))

    def test_productions_and_support_are_inspectable_without_retaining_answers(self):
        grammar = formatlearn.fit(teaching(FIRST))
        described = grammar.describe()
        self.assertTrue(described)
        self.assertTrue(all(evidence.examples for evidence in grammar.evidence))
        self.assertNotIn("oak", repr(grammar))
        self.assertNotIn("fir", repr(grammar))
        self.assertNotIn("red sky", repr(grammar))
        self.assertEqual(formatlearn.fit(teaching(FIRST)), grammar)

    def test_unsupported_and_oversized_inputs_fail_clearly(self):
        grammar = formatlearn.fit(teaching(FIRST))
        for source in ('"not/safe"', '"escaped\\ntext"', "1.5", "[7,]", '{"oak" 7}', "true garbage"):
            with self.subTest(source=source):
                with self.assertRaises(formatlearn.FormatError):
                    formatlearn.read(source, grammar)
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.read('"' + "a" * 40 + '"', grammar, max_chars=20)
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.read(write({"nested": [1, 2]}, FIRST), grammar, max_calls=4)
        with self.assertRaises(formatlearn.FormatError):
            formatlearn.fit(teaching(FIRST) + (formatlearn.FormatExample("1.5", 1.5),))

    def test_runtime_has_no_json_or_existing_parser_dependency(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("formatlearn.py", "formatflow.py", "formatfile.py"):
            tree = ast.parse((root / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name in {"json", "ast"} for alias in node.names))
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, {"json", "ast", "jsonlang", "jsonread", "jsonfile"})

    def test_learned_convention_reads_an_actual_permitted_unknown_suffix_file(self):
        grammar = formatlearn.fit(teaching(FIRST))
        value = {"meteor": [{"visible": True, "count": -17}, None], "station": "new ridge", "empty": []}
        source = write(value, FIRST)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "meteor.observation").write_text(source, encoding="utf-8")
            engine = Composer(formatflow, world, formatfile, width=1, horizon=16,
                              max_depth=4*len(source)+64, max_calls=8192)
            search = engine.explore(formatflow.Native,
                {"world": world.World((folder,), world.Policy(max_bytes=2048)),
                 "compass": world.Compass("meteor"), "grammar": grammar}, stop=lambda _: True)
            self.assert_native(search.choose().value.value, value)
            observed = [node.value for node in search.nodes if isinstance(node.value, world.DocumentView)
                        and node.value.document is not None]
            self.assertTrue(observed)
            self.assertTrue(observed[0].recognition.is_text)
            self.assertLessEqual(observed[0].bytes_read, 2048)
            self.assertTrue(any(event["kind"] == "reenter" for event in search.events))


if __name__ == "__main__":
    unittest.main()
