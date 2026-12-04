"""JSON outcomes use stdlib only as an independent test oracle."""
import ast
import json
from pathlib import Path
import random
import tempfile
import unittest

from vessel import Composer, Example
from vessel import jsonlang, jsonread
from vessel import world, jsonfile


class JSONReadingTests(unittest.TestCase):
    def test_unseen_nested_objects_and_arrays_match_the_oracle(self):
        sources = [
            '{"name":"Selene","counts":[1,-2,3.5],"active":true,"other":null}',
            '[[],{},[true,false,null],{"nested":{"value":["violet",17]}}]',
            ' { "a": [1, {"b": [2, 3]}], "empty": "" } \n',
            '{"same":1,"same":2,"list":[{},[],{"x":"z"}]}',
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(jsonread.read(source), json.loads(source))

    def test_strings_escapes_and_unicode_match_the_oracle(self):
        sources = [
            '"A novel 東京 garden 🌿"',
            r'"quote: \" slash: \/ backslash: \\ tab:\t line:\n"',
            r'"\b\f\n\r\t\u0041\u03bb"',
            r'"escaped zero:\u0000"',
            r'"rocket:\ud83d\ude80"',
            r'"unpaired:\ud800x\udfff"',
            r'{"\u006b":"value","arr":["\u00e9","\u4e2d"]}',
        ]
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(jsonread.read(source), json.loads(source))

    def test_literals_and_numbers_preserve_normal_numeric_types(self):
        for source in ("null", "true", "false", "0", "-0", "17", "-307", "1.25", "1e2", "-2.5E-3"):
            with self.subTest(source=source):
                actual, expected = jsonread.read(source), json.loads(source)
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), type(expected))

    def test_invalid_syntax_does_not_create_a_plausible_partial_result(self):
        sources = ["", " ", "01", "+1", "1.", "-.5", "[1,]", '{"a":1,}',
                   '{"a" 1}', "[1 2]", "true garbage", "nullx", "[", '{"a":}',
                   '"bad\\x20"', '"bad\nline"', '"unterminated', "NaN", "Infinity", "٠"]
        for source in sources:
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    jsonread.read(source)

    def test_value_cannot_be_skipped_when_closing_a_container(self):
        self.assertEqual(jsonread.read("[1]"), [1])
        self.assertEqual(jsonread.read('{"x":1}'), {"x": 1})
        self.assertEqual(jsonread.read('["a",[2],{"b":3}]'), ["a", [2], {"b": 3}])

    def test_explicit_resource_limits_reject_instead_of_hanging(self):
        with self.assertRaisesRegex(ValueError, "limit|budget|bounds"):
            jsonread.read('"' + "x" * 100 + '"', max_chars=20)
        with self.assertRaises(ValueError):
            jsonread.read("[" * 70 + "0" + "]" * 70)
        with self.assertRaises(ValueError):
            jsonread.read('{"a":[1,2,3]}', max_calls=4)
        with self.assertRaises(ValueError):
            jsonread.read("1e999")  # This prototype explicitly supports finite numbers.

    def test_string_reading_has_inspectable_heap_progress_and_reentry(self):
        source = '"a newly encountered string"'
        search = Composer(jsonlang, width=1, max_depth=80, max_calls=2048).explore(
            jsonlang.ParsedJSON, {"state": jsonlang.State(source)}, stop=lambda _: True)
        self.assertEqual(search.choose().value.value, json.loads(source))
        cursors = [node.value.cursor for node in search.nodes if isinstance(node.value, jsonlang.StringState)]
        self.assertGreater(max(cursors), min(cursors))
        self.assertTrue(any(event["kind"] == "reenter" for event in search.events))

    def test_examples_can_select_between_compatible_integer_interpretations(self):
        engine = Composer(jsonlang, width=3, max_depth=12, max_calls=128)
        candidates = engine.explore(jsonlang.ParsedJSON, {"state": jsonlang.State("7")}).candidates
        self.assertEqual({type(candidate.value.value) for candidate in candidates}, {int, float})
        engine.learn([Example(jsonlang.ParsedJSON, {"state": jsonlang.State("7")}, jsonlang.ParsedJSON(7.0))])
        self.assertIs(type(engine.solve(jsonlang.ParsedJSON, {"state": jsonlang.State("19")}).value), float)
        engine = Composer(jsonlang, width=3, max_depth=12, max_calls=128)
        engine.learn([Example(jsonlang.ParsedJSON, {"state": jsonlang.State("7")}, jsonlang.ParsedJSON(7))])
        self.assertIs(type(engine.solve(jsonlang.ParsedJSON, {"state": jsonlang.State("19")}).value), int)

    def test_production_has_no_json_library_dependency(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("jsonlang.py", "jsonread.py", "jsonfile.py"):
            tree = ast.parse((root / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name == "json" or alias.name.startswith("json.") for alias in node.names))
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse(node.module == "json" or (node.module or "").startswith("json."))

    def test_fresh_mixed_structures_match_values_and_nested_types(self):
        rng = random.Random(827)
        labels = ['Aster λ', 'a quote: " and a slash: \\', 'two\nlines\tthen a tab', '庭と星 🌟']

        def same(actual, expected):
            self.assertIs(type(actual), type(expected))
            self.assertEqual(actual, expected)
            if isinstance(expected, dict):
                for key in expected:
                    same(actual[key], expected[key])
            if isinstance(expected, list):
                for left, right in zip(actual, expected):
                    same(left, right)

        for index in range(8):
            value = {"case": index, "flags": [bool(index % 2), None],
                     "samples": [rng.randrange(-200, 200), round(rng.uniform(-5, 5), 3),
                                 {"label": rng.choice(labels), "empty": [[], {}]}]}
            source = json.dumps(value, ensure_ascii=bool(index % 2), separators=(",", ":"))
            with self.subTest(index=index):
                same(jsonread.read(source), json.loads(source))

    def test_fresh_bounded_unknown_suffix_file_supplies_a_parseable_object(self):
        source = r'{"world":{"name":"Aster","samples":[{"id":31,"ready":true},null,-0.125e2]},"note":"line\n\u03bb","empty":[{},[]]}'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aster.record"
            path.write_text(source, encoding="utf-8")
            engine = jsonread._reader(world, jsonfile)
            engine.max_depth = 4*len(source)+64
            engine.max_calls = 8192
            search = engine.explore(jsonlang.ParsedJSON,
                {"world": world.World((folder,), world.Policy(max_bytes=2048)),
                 "compass": world.Compass("aster")}, stop=lambda _: True)
            observed = next(node.value for node in search.nodes
                            if isinstance(node.value, world.DocumentView) and node.value.document is not None)
            self.assertFalse(observed.errors)
            self.assertTrue(observed.recognition.is_text)
            self.assertLessEqual(observed.bytes_read, 2048)
            self.assertEqual(search.choose().value.value, json.loads(source))

    def test_grammar_atoms_do_not_dispatch_or_recursively_invoke_each_other(self):
        path = Path(jsonlang.__file__)
        tree = ast.parse(path.read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        public = {name for name in functions if not name.startswith("_")}
        for name in public:
            calls = [node.func.id for node in ast.walk(functions[name])
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
            self.assertFalse(public & set(calls), (name, calls))
            self.assertFalse(any(isinstance(node, (ast.While, ast.For)) for node in ast.walk(functions[name])), name)


if __name__ == "__main__":
    unittest.main()
