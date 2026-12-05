import os
import tempfile
import unittest
from pathlib import Path

from vessel.lang import Tokens

FACING = Tokens(("notes",), "prompt")
from vessel.world import (Document, FileRef, Region, World, gates, glean, read_file,
                          survey_region, max_file_bytes, max_region_depth)


def build(root: Path, layout: dict) -> None:
    for name, content in layout.items():
        target = root / name
        if isinstance(content, dict):
            target.mkdir()
            build(target, content)
        else:
            target.write_bytes(content if isinstance(content, bytes)
                               else content.encode())


class LazyDiscoveryTest(unittest.TestCase):
    """Criterion 8: regions are revealed on demand; the world is never
    materialized in advance."""

    def test_survey_reveals_one_neighborhood_at_a_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), {"garden": {"rosemary.txt": "Rosemary likes sun.",
                                         "deep": {"moss.txt": "Moss sleeps."}},
                              "sea": {"tides.txt": "Tides breathe."}})
            world = World.at(tmp)
            (gate,) = gates(world)
            first = survey_region(gate, world)
            names = {entry.name for entry in first}
            self.assertEqual(names, {"garden", "sea"})
            # nothing below the horizon was touched
            self.assertTrue(all(isinstance(e, Region) for e in first))
            garden = next(e for e in first if e.name == "garden")
            second = survey_region(garden, world)
            self.assertEqual({e.name for e in second},
                             {"rosemary.txt", "deep"})

    def test_depth_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            world = World.at(tmp)
            deep = Region(tmp, "deep", max_region_depth)
            self.assertIsNone(survey_region(deep, world))


class SafetyTest(unittest.TestCase):
    def test_sensitive_hidden_oversized_binary_and_escapes(self):
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as elsewhere:
            root = Path(tmp)
            build(root, {
                "ok.txt": "A fine readable sentence.",
                "secret_token.txt": "nope",
                ".hidden.txt": "nope",
                "big.txt": "x" * (max_file_bytes + 1),
                "binary.bin": b"\xff\xfe\x00\x01",
            })
            outside = Path(elsewhere) / "outside.txt"
            outside.write_text("beyond the roots")
            world = World.at(tmp)
            (gate,) = gates(world)
            revealed = {e.name for e in survey_region(gate, world)}
            self.assertIn("ok.txt", revealed)
            self.assertNotIn("secret_token.txt", revealed)
            self.assertNotIn(".hidden.txt", revealed)

            self.assertIsNotNone(
                read_file(FileRef(str(root / "ok.txt"), "ok.txt"), world, FACING))
            self.assertIsNone(
                read_file(FileRef(str(root / "secret_token.txt"),
                                  "secret_token.txt"), world, FACING))
            self.assertIsNone(
                read_file(FileRef(str(root / "big.txt"), "big.txt"), world, FACING))
            self.assertIsNone(
                read_file(FileRef(str(root / "binary.bin"), "binary.bin"),
                          world, FACING))
            self.assertIsNone(
                read_file(FileRef(str(outside), "outside.txt"), world, FACING))

    def test_symlink_does_not_leave_the_roots(self):
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as elsewhere:
            secret = Path(elsewhere) / "beyond.txt"
            secret.write_text("private")
            link = Path(tmp) / "innocent.txt"
            os.symlink(secret, link)
            world = World.at(tmp)
            self.assertIsNone(
                read_file(FileRef(str(link), "innocent.txt"), world, FACING))


class GleanTest(unittest.TestCase):
    def test_glean_faces_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), {"notes.txt":
                              "Rosemary likes sun. Granite is heavy."})
            world = World.at(tmp)
            doc = read_file(FileRef(str(Path(tmp) / "notes.txt"),
                                    "notes.txt"), world, FACING)
            tokens = Tokens(("rosemary", "sun"), "prompt")
            material = glean(doc, tokens)
            self.assertIn("Rosemary likes sun.", material.sentences)
            self.assertNotIn("Granite is heavy.", material.sentences)
            self.assertIsNone(glean(doc, Tokens(("quokka",), "prompt")))

    def test_python_comments_and_docstrings_are_material_not_code(self):
        source = Document(
            'message = "# quokka is merely a string"\n'
            '# Quokka journeys stay inside their own heap.\n'
            'def travel():\n'
            '    """Quokka paths change as the heap evolves."""\n'
            '    raise RuntimeError("source must not execute")\n',
            "journey.py")
        material = glean(source, Tokens(("quokka",), "prompt"))
        self.assertIn("Quokka journeys stay inside their own heap.",
                      material.sentences)
        self.assertIn("Quokka paths change as the heap evolves.",
                      material.sentences)
        self.assertNotIn("quokka is merely a string",
                         " ".join(material.sentences))
        self.assertNotIn("raise RuntimeError", " ".join(material.sentences))

    def test_python_code_and_string_literals_are_not_comments(self):
        source = Document('quokka = "# quokka is a string"\n', "sample.py")
        self.assertIsNone(glean(source, Tokens(("quokka",), "prompt")))

    def test_source_is_recognized_from_structure_not_filename(self):
        source = Document(
            "# Quokka paths begin nearby\n"
            "# and lead through the heap.\n"
            "def journey():\n"
            "    pass\n", "notes")
        material = glean(source, Tokens(("quokka",), "prompt"))
        self.assertEqual(material.sentences,
                         ("Quokka paths begin nearby and lead through the heap.",))


if __name__ == "__main__":
    unittest.main()
