from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

from vessel.app import answer, train
from vessel.corpus import read, Corpus, Document
from vessel.model import fit, save, load
from vessel import text
from vessel.tests.test_compose import module
from vessel import Heap, Missing
from vessel.app import composer
from vessel.flow import Request, respond
from vessel import world, formatflow, formatlearn
import json


SAMPLES = Path(__file__).resolve().parents[1] / "samples"


class MachineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.report = train(read([SAMPLES]))

    def test_sample_training_and_competing_routes(self):
        search = answer(self.model, "What soil does rosemary prefer?")
        self.assertIn("Rosemary", search.choose().value)
        routes = {tuple(k.rsplit(".", 1)[-1] for k in c.route) for c in search.candidates}
        self.assertTrue(any("quote" in route for route in routes))
        self.assertTrue(any("combine" in route for route in routes))
        self.assertTrue(any("finish" in route for route in routes))
        self.assertTrue(any(e["kind"] == "reenter" for e in search.events))
        self.assertGreater(sum(bool(row["credit"]) for row in self.report), 0)

    def test_conversation_training_changes_response_and_probability(self):
        before = fit(Corpus((Document("plain.txt", "Welcome. The forest grows slowly."),), (), ()))
        after, report = train(Corpus((Document("plain.txt", "Welcome. The forest grows slowly."),
                                    Document("teaching.jsonl", '{"user":"hello","assistant":"Welcome aboard the silver vessel."}')),
                                   (), ()))
        old = answer(before, "hello").choose().value
        new = answer(after, "hello").choose().value
        self.assertNotEqual(old, new)
        self.assertIn("silver vessel", new.lower())
        self.assertGreater(after.likelihood("Welcome aboard the silver vessel."), before.likelihood("Welcome aboard the silver vessel."))
        self.assertTrue(report[0]["credit"])

    def test_new_training_file_changes_response_with_live_world_held_fixed(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as live:
            root = Path(folder)
            (root / "first.txt").write_text("The observatory opens at dusk.")
            before, _ = train(read([root]))
            (root / "new.txt").write_text("The observatory telescope is named Skylark.")
            after, _ = train(read([root]))
            # Isolate learning from live observation: both snapshots see the
            # same empty live world while retaining their own teaching data.
            before, after = replace(before, roots=(live,)), replace(after, roots=(live,))
            prompt = "What is the observatory telescope named?"
            self.assertNotIn("Skylark", answer(before, prompt).choose().value)
            self.assertIn("Skylark", answer(after, prompt).choose().value)

    def test_new_function_enters_search_without_app_edit(self):
        extension = module('''
from vessel.flow import Draft, Prompt
def investigate(prompt: Prompt) -> Draft:
    return Draft("Rosemary prefers sunlight and well drained soil. Rosemary soil.")
''')
        search = answer(self.model, "rosemary soil", extensions=(extension,))
        self.assertTrue(any("investigate" in k for c in search.candidates for k in c.route))

    def test_generation_is_deterministic_and_not_only_retrieval(self):
        search = answer(self.model, "How do plants learn?")
        generated = [c.value for c in search.candidates if any(k.endswith(".finish") for k in c.route)]
        self.assertTrue(generated)
        self.assertEqual([(c.value, c.score) for c in search.candidates],
                         [(c.value, c.score) for c in answer(self.model, "How do plants learn?").candidates])
        # This assertion tests recombination ability, not semantic correctness.
        self.assertTrue(any(value not in {d.text for d in self.model.documents} for value in generated))

    def test_json_round_trip_preserves_response_and_preferences(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            save(self.model, path)
            restored = load(path)
            self.assertEqual(restored, self.model)
            self.assertEqual(answer(restored, "rosemary").choose().value, answer(self.model, "rosemary").choose().value)

    def test_conversation_prompt_update_invalidates_previous_turn(self):
        heap = Heap()
        first = answer(self.model, "rosemary", heap=heap)
        self.assertIn("Rosemary", first.choose().value)
        second = answer(self.model, "observatory", history=("rosemary", first.choose().value), heap=heap)
        self.assertIn("observatory", second.choose().value)
        self.assertTrue(any(e["kind"] == "update" for e in second.events))
        with self.assertRaises(Missing):
            first.choose()

    def test_learned_result_survives_relocated_context_bindings(self):
        prompt = "I enjoy bookbinding."
        usual = answer(self.model, prompt).choose().value
        relocated = composer(self.model).explore(respond, {"previous_worlds": self.model,
                                                         "current_request": Request(prompt)})
        self.assertEqual(relocated.choose().value, usual)
        self.assertIn("bookbinding", usual.lower())

    def test_lazy_new_file_supplies_new_material_without_retraining(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Neutral regions remain available; the desired file must support
            # the selected answer, rather than merely occur somewhere visited.
            (root / "unvisited_pocket_7109").mkdir()
            (root / "unvisited_pocket_7109" / "unrelated.txt").write_text("Unvisited distant material.")
            situated = replace(self.model, roots=(str(root),))
            prompt = "Which signal does the heliotrope station use?"
            self.assertNotIn("zephyr", answer(situated, prompt).choose().value.lower())
            (root / "heliotrope.txt").write_text("The heliotrope station uses the zephyr signal.")
            search = answer(situated, prompt)
            self.assertIn("zephyr", search.choose().value.lower())
            pending, seen = [search.choose().node], set()
            while pending:
                index = pending.pop()
                if index not in seen:
                    seen.add(index)
                    pending.extend(search.nodes[index].parents)
            views = [search.nodes[index].value for index in seen
                     if type(search.nodes[index].value).__name__ == "DocumentView"]
            self.assertTrue(views)
            self.assertTrue(any(view.region.relative == "heliotrope.txt" for view in views))
            self.assertTrue(any("read:heliotrope.txt" in view.trail for view in views))
            self.assertNotIn("zephyr", " ".join(d.text for d in situated.documents).lower())

    def test_read_boundaries_secrets_binary_sizes_and_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "root"
            root.mkdir()
            (parent / "outside.txt").write_text("not permitted")
            (root / "safe.txt").write_text("permitted")
            (root / "secret.txt").write_text("sensitive")
            (root / ".env").write_text("sensitive")
            (root / "token.txt").write_text("sensitive")
            (root / "binary.txt").write_bytes(b"a\0b")
            (root / "bad.txt").write_bytes(b"\xff")
            (root / "huge.txt").write_text("x" * 101)
            (root / "ignore.txt").write_text("excluded")
            (root / "link.txt").symlink_to(parent / "outside.txt")
            (root / "linked").symlink_to(parent, target_is_directory=True)
            corpus = read([root], max_bytes=100, exclude=("ignore*",))
            self.assertEqual([d.path for d in corpus.documents], ["safe.txt"])
            self.assertGreaterEqual(len(corpus.skipped), 7)
            self.assertEqual(len(read([root], max_files=1).documents), 1)
            self.assertEqual(len(read([root], max_total=1).documents), 0)
            with self.assertRaises(ValueError):
                read([root / "linked"])
            with patch("vessel.corpus.os.open", side_effect=PermissionError("denied")):
                unreadable = read([root])
                self.assertFalse(unreadable.documents)
                self.assertIn("unreadable", str(unreadable.skipped))

    def test_bad_jsonl_reports_location(self):
        with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
            fit(Corpus((Document("bad.jsonl", "not json"),), (), ()))

    def test_cli_help_invalid_input_and_interaction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "model.json")
            teaching = Path(folder) / "teaching"
            teaching.mkdir()
            (teaching / "garden.txt").write_text("Rosemary prefers sunlight and well drained soil.")
            trained = subprocess.run([sys.executable, "-m", "vessel", "t", str(teaching), "-m", path], capture_output=True, text=True)
            self.assertEqual(trained.returncode, 0, trained.stderr)
            chat = subprocess.run([sys.executable, "-m", "vessel", "c", "-m", path], input="rosemary\n/quit\n", capture_output=True, text=True)
            self.assertEqual(chat.returncode, 0, chat.stderr)
            self.assertIn("Rosemary", chat.stdout)
            bad = subprocess.run([sys.executable, "-m", "vessel", "chat", "-m", path, ""], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            help_result = subprocess.run([sys.executable, "-m", "vessel", "--help"], capture_output=True, text=True)
            self.assertIn("train", help_result.stdout)

    def test_sample_model_greets_without_quoting_irrelevant_live_material(self):
        # This deliberately reuses the full real sample-trained model. A small
        # fixture previously passed while the actual model quoted unrelated
        # files for a greeting; that scaling regression must remain visible.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            notes = ("A nearby note contains a short sentence.",
                     "Another permitted document is available here.")
            for index in range(12):
                (root / f"note_{index:02}.txt").write_text(notes[0], encoding="utf-8")
            nested = root / "a1"
            nested.mkdir()
            for index in range(8):
                (nested / f"item_{index:02}.note").write_text(notes[1], encoding="utf-8")
            search = answer(replace(self.model, roots=(str(root),)), "Hi, can we chat?")
            chosen = search.choose()
            reply = chosen.value
            diagnostic = f"reply={reply!r}, score={chosen.score}, route={chosen.route}, evidence={chosen.evidence}"
            self.assertRegex(reply.casefold(), r"\b(hello|hi|hey|welcome|nice|ready|chat|good|well|talk)\b", diagnostic)
            for note in notes:
                self.assertNotIn(note.casefold().rstrip("."), reply.casefold(), diagnostic)

    def test_sample_model_selects_native_field_with_learned_grammar_ancestry(self):
        self.assertIsInstance(self.model.grammar, formatlearn.Grammar)
        expected = {"harbor": {"signal": "magenta", "level": 29}, "open": True}
        source = json.dumps(expected, separators=(",", ":"))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "harbor.observation").write_text(source, encoding="utf-8")
            search = answer(replace(self.model, roots=(folder,)), "What is the harbor signal?")
            chosen = search.choose()
            diagnostic = f"reply={chosen.value!r}, score={chosen.score}, route={chosen.route}, evidence={chosen.evidence}"
            self.assertIn("magenta", chosen.value.casefold(), diagnostic)
            self.assertNotIn(source, chosen.value, "A selected raw source quote is not a parsed-field answer; " + diagnostic)
            pending, indices = [chosen.node], set()
            while pending:
                index = pending.pop()
                if index not in indices:
                    indices.add(index)
                    pending.extend(search.nodes[index].parents)
            nodes = [search.nodes[index] for index in indices]
            self.assertTrue(any(isinstance(node.value, formatflow.Native) and node.value.value == expected for node in nodes),
                            "The full parsed native object must causally support the winner; " + diagnostic)
            self.assertTrue(any(isinstance(node.value, formatlearn.Grammar) and node.value == self.model.grammar for node in nodes),
                            "The winning reading must use the actually learned grammar; " + diagnostic)
            self.assertTrue(any(isinstance(node.value, world.DocumentView) and node.value.document is not None
                                and node.value.document.text == source for node in nodes), diagnostic)

    def test_string_operations(self):
        self.assertEqual(text.pluralize("berry"), "berries")
        self.assertEqual(text.normalize("Hello,  WORLD!"), "hello world")
        self.assertEqual(text.ngrams(["a", "b", "c"]), [("a", "b"), ("b", "c")])
        self.assertEqual(text.frequencies(["a", "a", "b"]), {"a": 2, "b": 1})


if __name__ == "__main__":
    unittest.main()
