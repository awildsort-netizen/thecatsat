import tempfile
import unittest
from pathlib import Path

from vessel import Budget
from vessel.learn import train
from vessel.machine import Machine, fallback
from vessel.model import Model

SAMPLES = Path(__file__).parent.parent / "samples"


def trained() -> Model:
    if not hasattr(trained, "model"):
        trained.model = train(SAMPLES)                     # type: ignore
    return trained.model                                   # type: ignore


class TrainingInfluenceTest(unittest.TestCase):
    """Criterion 11: training on sample conversations measurably influences
    responses and navigation."""

    def test_untrained_versus_trained_reply(self):
        blank = Machine(Model())
        heap = blank.conversation()
        before, _ = blank.respond(heap, "what is rosemary")
        self.assertEqual(before, fallback)

        taught = Machine(trained())
        after, _ = taught.respond(taught.conversation(), "what is rosemary")
        self.assertIn("rosemary", after.lower())
        self.assertNotEqual(before, after)

    def test_calibration_earns_navigation_credit(self):
        model = trained()
        self.assertGreater(model.credit.get("quote_reply", 0.0), 0.0)
        self.assertGreater(model.credit.get("recall", 0.0), 0.0)

    def test_rehearsal_earns_world_navigation_credit(self):
        """Field exercises teach which ground is promising: the world route
        and its actual wirings earn credit, with nothing configured."""
        model = trained()
        for capability in ("gates", "survey_region", "read_file", "glean"):
            self.assertGreater(model.credit.get(capability, 0.0), 0.0,
                               capability)
        self.assertTrue(any("<" in key for key in model.credit),
                        "no provenance affinities learned")
        self.assertGreater(model.credit.get("role=document", 0.0), 0.0)
        self.assertIn("glean:doc<read_file", model.credit)

    def test_learned_affinities_shorten_the_world_journey(self):
        """Navigation credit makes exploration cheaper without changing the
        destination — learned ground, not a memorized path."""
        model = trained()
        blank = Model(seed=model.seed, starts=model.starts,
                      transitions=model.transitions, affinity=model.affinity,
                      lessons=model.lessons)        # same language, no credit
        roots = (str(SAMPLES / "world"),)
        question = "how often does halley return"
        taught = Machine(model, roots)
        taught_reply, taught_trace = taught.respond(taught.conversation(),
                                                    question)
        naive = Machine(blank, roots)
        naive_reply, naive_trace = naive.respond(naive.conversation(),
                                                 question)
        self.assertEqual(taught_reply, naive_reply)
        self.assertLess(taught_trace.counters["calls"],
                        naive_trace.counters["calls"])

    def test_credit_changes_the_journey_not_just_the_words(self):
        """The same medium navigates to different winners under different
        learned credit; the choice is steered, not hard-coded."""
        model = trained()
        linger = Budget(calls=256, patience=40)
        quoting = Machine(model)       # calibration favored quoting lessons
        _, quote_trace = quoting.respond(quoting.conversation(),
                                         "do you like the rain", linger)
        drifting = Model(seed=model.seed, starts=model.starts,
                         transitions=model.transitions,
                         affinity=model.affinity, lessons=model.lessons,
                         credit={"seed_draft": 2.0, "extend_draft": 2.0,
                                 "finish_draft": 3.0})
        wandering = Machine(drifting)
        _, drift_trace = wandering.respond(wandering.conversation(),
                                           "do you like the rain",
                                           Budget(calls=256, patience=40))
        self.assertEqual(quote_trace.winner["producer"], "quote_reply")
        self.assertEqual(drift_trace.winner["producer"], "finish_draft")


class CorpusGrowthTest(unittest.TestCase):
    """Criterion 12: adding a corpus file changes later responses through
    lazy discovery, with no application-code changes."""

    def test_new_file_is_found_on_the_next_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            machine = Machine(trained(), (tmp,))
            heap = machine.conversation()
            before, _ = machine.respond(heap, "what is a quokka")
            self.assertEqual(before, fallback)

            (Path(tmp) / "quokka.txt").write_text(
                "A quokka is a small smiling wallaby from Rottnest Island.")
            after, _ = machine.respond(heap, "what is a quokka")
            self.assertIn("quokka", after.lower())
            self.assertIn("wallaby", after.lower())

    def test_retraining_absorbs_new_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lessons.jsonl"
            source.write_text(
                '{"user": "what is a numbat", '
                '"assistant": "A numbat is a striped termite eater."}\n')
            model = train(tmp)
            machine = Machine(model)
            reply, _ = machine.respond(machine.conversation(),
                                       "what is a numbat")
            self.assertIn("termite", reply.lower())


if __name__ == "__main__":
    unittest.main()
