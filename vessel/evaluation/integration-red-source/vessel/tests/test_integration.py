"""Visible DEVELOPMENT contracts for ordinary chat over evolving file material.

These deliberately use app.answer/CLI, not a separately assembled parser or
world composer. Names and wording here are available for implementation work;
none of these cases can later be presented as fresh confirmation evidence.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from vessel import Heap, formatflow, formatlearn, world
from vessel.app import answer, train
from vessel.corpus import Corpus, Document
from vessel.model import save


def teaching_corpus(with_format=False):
    rows = (
        {"user": "Which color does the pilot lamp show?", "assistant": "The pilot lamp shows green."},
        {"user": "What is the spare lamp color?", "assistant": "The spare lamp shows white."},
    )
    documents = [Document("dialogue.jsonl", "\n".join(json.dumps(row) for row in rows)),
                 Document("seed.txt", "The training bell rings softly.")]
    if with_format:
        # JSON is used only to produce source/native teaching examples, never to
        # decode the discovered runtime file in these tests or application code.
        values = ["ash", "elm", "blue sky", 7, -3, True, False, None,
                  [], [7], [7, -3], ["ash", True, None],
                  {}, {"ash": 7}, {"ash": 7, "elm": -3}, {"elm": False}]
        documents.append(Document("format.jsonl", "\n".join(
            json.dumps({"source": json.dumps(value, separators=(",", ":")), "value": value})
            for value in values)))
    return Corpus(tuple(documents), (), ())


def ancestry(search):
    pending = [search.choose().node]
    seen = set()
    while pending:
        index = pending.pop()
        if index not in seen:
            seen.add(index)
            pending.extend(search.nodes[index].parents)
    return [search.nodes[index] for index in sorted(seen)]


class LiveFileIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = train(teaching_corpus())

    def situation(self, folder):
        # The CLI's --root uses this same ordinary configuration change. No
        # additional modules, factories, providers or per-file registry enter.
        return replace(self.base, roots=(str(Path(folder).resolve()),))

    def assert_observed_winner(self, search, expected_word):
        reply = search.choose().value
        self.assertIn(expected_word.casefold(), reply.casefold(),
                      f"Selected reply did not use the new permitted material: {reply!r}")
        views = [node.value for node in ancestry(search) if isinstance(node.value, world.DocumentView)
                 and node.value.document is not None]
        self.assertTrue(any(expected_word.casefold() in view.document.text.casefold() for view in views),
                        "Expected material must causally support the winner, not merely exist elsewhere on the heap")
        return reply

    def test_new_file_changes_winning_api_response_without_retraining(self):
        with tempfile.TemporaryDirectory() as folder:
            model = self.situation(folder)
            path = Path(folder) / "beacon.txt"
            path.write_text("The beacon flashes violet.", encoding="utf-8")
            search = answer(model, "Which color does the beacon flash?")
            self.assert_observed_winner(search, "violet")
            self.assertIs(model.language, self.base.language)
            self.assertEqual(model.pairs, self.base.pairs)

    def test_renamed_file_in_neutral_nested_directories_remains_available(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = self.situation(folder)
            original = root / "relay.txt"
            original.write_text("The relay lamp shines amber.", encoding="utf-8")
            query = "Which color does the relay lamp show?"
            with self.subTest(location="original"):
                self.assert_observed_winner(answer(model, query), "amber")
            destination = root / "a1" / "b2" / "c3" / "leaf.note"
            destination.parent.mkdir(parents=True)
            original.rename(destination)
            with self.subTest(location="renamed_nested"):
                self.assert_observed_winner(answer(model, query), "amber")

    def test_later_metadata_pages_can_supply_the_winning_fact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # More than one public metadata page. Choose the last actual
            # directory entry, so the test does not assume scandir ordering.
            for index in range(world.Policy().max_entries + 24):
                (root / f"entry_{index:03}.note").write_text("An unrelated note is stored here.", encoding="utf-8")
            with os.scandir(root) as entries:
                names = [entry.name for entry in entries]
            selected = root / names[-1]
            label = selected.stem.replace("_", " ")
            selected.write_text(f"Archive {label} records that the prism lamp is vermilion.", encoding="utf-8")
            query = f"In archive {label}, what color is the prism lamp?"
            self.assert_observed_winner(answer(self.situation(folder), query), "vermilion")

    def test_changed_file_changes_later_reply_in_the_same_conversation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "arc.txt"
            path.write_text("The arc lamp flashes indigo.", encoding="utf-8")
            model, heap = self.situation(folder), Heap()
            query = "Which color does the arc lamp flash?"
            first = answer(model, query, heap=heap)
            old = first.choose().value
            with self.subTest(revision="initial"):
                self.assert_observed_winner(first, "indigo")
            path.write_text("The arc lamp flashes saffron.", encoding="utf-8")
            second = answer(model, query, history=(query, old), heap=heap)
            with self.subTest(revision="updated"):
                new = self.assert_observed_winner(second, "saffron")
                self.assertNotIn("indigo", new.casefold())

    def test_normal_cli_root_discovers_new_content_and_explains_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            live = root / "live"
            live.mkdir()
            (live / "cairn.note").write_text("The cairn marker glows turquoise.", encoding="utf-8")
            checkpoint = root / "model.json"
            save(self.base, checkpoint)
            result = subprocess.run([sys.executable, "-m", "vessel", "chat", "-m", str(checkpoint),
                                     "-r", str(live), "Which color does the cairn marker glow?", "--trace"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            trace, stop = json.JSONDecoder().raw_decode(result.stdout)
            reply = result.stdout[stop:].strip()
            self.assertIn("turquoise", reply.casefold(), reply)
            self.assertTrue(trace.get("candidates"))
            self.assertTrue(any(row.get("type") == "DocumentView" and "cairn.note" in row.get("value", "")
                                for row in trace.get("heap", ())),
                            "CLI trace should show the permitted document actually observed")


class LearnedFileValueIntegrationTests(unittest.TestCase):
    def test_ordinary_training_and_chat_select_a_learned_parsed_value(self):
        model, _ = train(teaching_corpus(with_format=True))
        self.assertIsInstance(model.grammar, formatlearn.Grammar,
                              "Normal training must retain the grammar learned from native examples")
        native = {"harbor": {"signal": "magenta", "level": 29}, "open": True}
        source = json.dumps(native, separators=(",", ":"))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "harbor.observation").write_text(source, encoding="utf-8")
            live_model = replace(model, roots=(folder,))
            search = answer(live_model, "What is the harbor signal?")
            reply = search.choose().value
            self.assertIn("magenta", reply.casefold(), reply)
            self.assertNotEqual(reply.strip(), source, "A raw source quote does not demonstrate native-value use")
            nodes = ancestry(search)
            parsed = [node.value for node in nodes if isinstance(node.value, formatflow.Native)]
            self.assertTrue(parsed, "A Native result must causally support the selected response")
            self.assertTrue(any(item.value == native for item in parsed),
                            "The causal parsed object must equal the file's unseen nested native value")
            self.assertTrue(any(isinstance(node.value, formatlearn.Grammar) for node in nodes),
                            "The learned Grammar must participate in the winning ancestry")
            self.assertTrue(any(isinstance(node.value, world.DocumentView) and node.value.document is not None
                                and node.value.document.text == source for node in nodes))


if __name__ == "__main__":
    unittest.main()
