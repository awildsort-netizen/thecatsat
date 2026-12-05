"""Lessons in looking. The marked tests are the specimens; the journeys
check that a prompt, a rare name, a faced page, a previous reply, and a
title each select their own sentence."""
import unittest
from pathlib import Path

from vessel import Budget, Heap, compose
from vessel.lang import Material, Reply, Tokens
from vessel.learn import observe_exchange
from vessel.model import Model
from vessel.template import Ink, Speech, lessons, train
from vessel.world import Document


class AttendLessons(unittest.TestCase):
    @train
    def test_the_prompt_keeps_its_own_words(self):
        asked = "photosynthesis"
        sentence = "Light drives " + asked + " in the leaf."
        self.assertEqual(sentence, "Light drives photosynthesis in the leaf.")

    @train
    def test_a_rare_name_outranks_a_repeated_word(self):
        rare = "Mansa Musa"
        choice = rare + " ruled the Mali Empire."
        self.assertEqual(choice, "Mansa Musa ruled the Mali Empire.")

    @train
    def test_the_faced_page_is_the_one_open(self):
        page = "mali-empire.txt"
        answer = "The faced page is " + page + "."
        self.assertEqual(answer, "The faced page is mali-empire.txt.")

    @train
    def test_a_followup_stays_with_the_previous_reply(self):
        earlier = "Mansa Musa"
        follow = "The follow-up stays with " + earlier + "."
        self.assertEqual(follow, "The follow-up stays with Mansa Musa.")

    @train
    def test_the_title_selects_its_file(self):
        title = "Mali Empire"
        found = "The title " + title + " selects the file."
        self.assertEqual(found, "The title Mali Empire selects the file.")

    def test_these_lessons_cut_a_slot_for_each_look(self):
        found = lessons(Path(__file__).read_text(encoding="utf-8"))
        texts = [lesson.template.text for lesson in found]
        self.assertIn("Light drives {asked} in the leaf.", texts)
        self.assertIn("{rare} ruled the Mali Empire.", texts)
        self.assertIn("The faced page is {page}.", texts)
        self.assertIn("The follow-up stays with {earlier}.", texts)
        self.assertIn("The title {title} selects the file.", texts)

    def test_the_composer_can_speak_a_lesson(self):
        heap = Heap("lesson")
        heap.add(Document(Path(__file__).read_text(encoding="utf-8"),
                          Path(__file__).name), "document")
        out = compose(Speech, heap, budget=Budget(calls=96, patience=8))
        self.assertEqual(out.entity.producer, "speak")
        taught = {
            "Light drives photosynthesis in the leaf.",
            "Mansa Musa ruled the Mali Empire.",
            "The faced page is mali-empire.txt.",
            "The follow-up stays with Mansa Musa.",
            "The title Mali Empire selects the file.",
        }
        self.assertIn(out.value.text, taught)

    def test_a_rare_name_transfers_to_an_unseen_one(self):
        found = lessons(Path(__file__).read_text(encoding="utf-8"))
        template = next(lesson.template for lesson in found
                        if lesson.template.text == "{rare} ruled the Mali Empire.")
        heap = Heap("transfer")
        heap.add(template, "template")
        heap.add(Ink("rare", "Askia Muhammad"), "ink")
        out = compose(Speech, heap, budget=Budget(calls=32, patience=4))
        self.assertEqual(out.value.text, "Askia Muhammad ruled the Mali Empire.")

    def test_the_prompt_selects_its_sentence(self):
        reply = _ask(
            ("Light drives photosynthesis in the leaf.",
             "History is the study of the past."),
            ("photosynthesis",))
        self.assertEqual(reply, "Light drives photosynthesis in the leaf.")

    def test_a_repeated_word_loses_to_a_name_that_appears_once(self):
        reply = _ask(
            ("History is the study of the past.",
             "History records the history of people.",
             "Mansa Musa ruled the Mali Empire."),
            ("history", "mali"))
        self.assertEqual(reply, "Mansa Musa ruled the Mali Empire.")

    def test_an_unseen_name_wins_the_same_way(self):
        reply = _ask(
            ("History is the study of the past.",
             "History records the history of people.",
             "Askia Muhammad ruled the Songhai Empire."),
            ("history", "songhai"))
        self.assertEqual(reply, "Askia Muhammad ruled the Songhai Empire.")

    def test_the_title_words_select_that_sentence(self):
        reply = _ask(
            ("The Mali Empire was an empire in West Africa.",
             "History is the study of the past."),
            ("mali", "empire"))
        self.assertEqual(reply, "The Mali Empire was an empire in West Africa.")

    def test_a_page_opened_toward_the_prompt_keeps_its_origin(self):
        heap = Heap("faced")
        heap.add(Tokens(("empire",), "prompt"), "tokens")
        heap.add(Document("The Mali Empire was in West Africa.",
                          "mali-empire.txt", ("empire",)), "document")
        out = compose(Reply, heap, budget=Budget(calls=48, patience=6))
        self.assertEqual(out.value.text, "The Mali Empire was in West Africa.")
        self.assertEqual(out.value.origin, "mali-empire.txt")

    def test_a_taught_followup_returns_that_reply(self):
        model = Model()
        taught = "Mansa Musa traveled to Mecca."
        observe_exchange(model, "where did Mansa travel", taught)
        heap = Heap("follow")
        heap.add(model, "model")
        heap.add(Tokens(("where", "did", "mansa", "travel"), "prompt"), "tokens")
        out = compose(Reply, heap, budget=Budget(calls=64, patience=8),
                      accept=lambda reply: reply.text == taught)
        self.assertEqual(out.value.text, taught)
        self.assertEqual(out.entity.producer, "quote_reply")


def _ask(sentences, words) -> str:
    heap = Heap("attend")
    heap.add(Material(tuple(sentences), "library"), "material")
    heap.add(Tokens(tuple(words), "prompt"), "tokens")
    out = compose(Reply, heap, budget=Budget(calls=48, patience=6))
    return out.value.text


if __name__ == "__main__":
    unittest.main()
