"""`@train` tests are lessons. This file is one of them: the composer reads it."""
import unittest
from pathlib import Path

from vessel import Budget, Heap, compose
from vessel.template import Ink, Speech, fill, lessons, render, train
from vessel.world import Document


class TrainMarkTest(unittest.TestCase):
    @train
    def test_lesson_opened_line(self):
        opened = "notes.txt"
        line = "Opened\n  " + opened
        self.assertEqual(line, "Opened\n  notes.txt")

    def test_this_file_cuts_the_marked_assertion(self):
        found = lessons(Path(__file__).read_text(encoding="utf-8"))
        texts = [lesson.template.text for lesson in found]
        self.assertIn("Opened\n  {opened}", texts)

    def test_an_unmarked_test_is_not_a_lesson(self):
        source = (
            "def test_plain(self):\n"
            "    opened = 'notes.txt'\n"
            "    self.assertEqual(line, 'Opened\\n  notes.txt')\n"
        )
        self.assertIsNone(lessons(source))

    def test_an_fstring_assertion_names_its_holes(self):
        source = (
            "@train\n"
            "def test_winner(self):\n"
            "    producer = 'finish_draft'\n"
            "    self.assertEqual(why, f'Winner: {producer}')\n"
        )
        found = lessons(source)
        self.assertEqual(found[0].template.text, "Winner: {producer}")
        self.assertEqual(found[0].inks, (Ink("producer", "finish_draft"),))

    def test_a_longer_value_keeps_its_span(self):
        source = (
            "@train\n"
            "def test_span(self):\n"
            "    kind = 'notes'\n"
            "    opened = 'notes.txt'\n"
            "    self.assertEqual(line, 'Opened\\n  notes.txt')\n"
        )
        found = lessons(source)
        self.assertEqual(found[0].template.text, "Opened\n  {opened}")

    def test_a_value_claimed_by_two_names_stays_ambiguous(self):
        source = (
            "@train\n"
            "def test_tie(self):\n"
            "    left = 'stone'\n"
            "    right = 'stone'\n"
            "    self.assertEqual(thing, 'stone')\n"
        )
        found = lessons(source)
        self.assertEqual(found[0].template.text, "{left|right}")
        self.assertEqual(found[0].inks, (Ink("left", "stone"), Ink("right", "stone")))
        self.assertIsNone(render(found[0].template))
        chosen = fill(found[0].template, Ink("right", "slate"))
        self.assertEqual(render(chosen).text, "slate")

    def test_the_composer_reads_this_file_and_fills_the_lesson(self):
        heap = Heap("lesson")
        heap.add(Document(Path(__file__).read_text(encoding="utf-8"),
                          Path(__file__).name), "document")
        out = compose(Speech, heap, budget=Budget(calls=64, patience=8))
        self.assertEqual(out.value.text, "Opened\n  notes.txt")
        self.assertEqual(out.entity.producer, "speak")

    def test_the_same_template_takes_ink_the_test_did_not_use(self):
        found = lessons(Path(__file__).read_text(encoding="utf-8"))
        template = next(lesson.template for lesson in found
                        if lesson.template.text == "Opened\n  {opened}")
        heap = Heap("transfer")
        heap.add(template, "template")
        heap.add(Ink("opened", "harbor.log"), "ink")
        out = compose(Speech, heap, budget=Budget(calls=32, patience=4))
        self.assertEqual(out.value.text, "Opened\n  harbor.log")

    def test_rehearsal_credits_cutting_and_filling(self):
        from vessel.learn import rehearse_templates
        from vessel.model import Model

        model = Model()
        rehearse_templates(model)
        for capability in ("lessons_of", "fill", "speak"):
            self.assertGreater(model.credit.get(capability, 0.0), 0.0,
                               capability)
        held = dict(model.credit)
        rehearse_templates(model)
        self.assertEqual(model.credit, held)
        self.assertTrue(model.seen)


if __name__ == "__main__":
    unittest.main()
