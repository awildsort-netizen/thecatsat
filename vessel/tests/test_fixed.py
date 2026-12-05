"""Two cycles, one held-out name, and the dynamics the run did not hit."""
import unittest
from pathlib import Path
import tempfile

from vessel.fixed import (classify, cycle, departures, period_of,
                         reproduction, run)
from vessel.model import Model
from vessel.template import Ink, marked_form

_LESSON = '''\
class Greeting:
    @train
    def test_greeting(self):
        name = "Ada"
        self.assertEqual(greeting, "Hello Ada")
'''

_HELD = '''\
def test_unseen(self):
    name = "Joel"
    self.assertEqual(greeting, "Hello Joel")
'''

_REPORT = Path(__file__).resolve().parents[1] / "run" / "fixedpoint.md"


def _form(templates, passed=True, held="Hello Joel"):
    return {
        "templates": templates,
        "structure": ["s"],
        "held": held,
        "passed": passed,
        "credit": [],
        "indexed": ["lesson.py"],
        "unmarked": ["held.py"],
    }


class FixedPointTest(unittest.TestCase):
    def test_two_cycles_transfer_ada_to_joel_without_inflating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lesson.py").write_text(_LESSON, encoding="utf-8")
            (root / "held.py").write_text(_HELD, encoding="utf-8")
            result = run(root, Ink("name", "Joel"), _REPORT)
        self.assertEqual(result["verdict"], "stable")
        self.assertIsNone(result["period"])
        self.assertIsNone(result["reproduction"])
        first, second = result["cycles"]
        self.assertEqual(first["reabsorbed"], ["Hello Ada"])
        self.assertEqual(first["form"]["held"], "Hello Joel")
        self.assertEqual(first["form"]["templates"], ["Hello {name}"])
        self.assertNotIn("Joel", first["form"]["templates"][0])
        self.assertNotIn("Ada", first["form"]["templates"][0])
        self.assertEqual(first["form"]["indexed"], ["lesson.py"])
        self.assertEqual(first["form"]["unmarked"], ["held.py"])
        self.assertEqual(first["form"]["credit"], second["form"]["credit"])
        self.assertEqual(first["seen"], ["template:Hello {name}"])
        self.assertEqual(second["seen"], first["seen"])
        self.assertEqual(first["copies"], 1)
        self.assertIn("render", first["traces"][-1]["route"])
        self.assertNotIn("document", first["traces"][-1]["ancestry"])
        self.assertIn("document", first["traces"][0]["ancestry"])
        self.assertTrue(result["claims"]["source_reabsorption"])
        self.assertTrue(result["claims"]["template_transfer"])
        self.assertTrue(result["claims"]["snapshot_round_trip"])
        self.assertTrue(result["claims"]["warm_reconstruction"])
        self.assertFalse(result["claims"]["cold_bootstrap"])
        self.assertFalse(result["claims"]["composer_self_hosting"])
        self.assertTrue(_REPORT.is_file())
        self.assertIn("stable", _REPORT.read_text(encoding="utf-8"))

    def test_a_new_lesson_moves_the_fixed_point(self):
        extra = (
            "@train\n"
            "def test_place(self):\n"
            "    place = 'harbor'\n"
            "    self.assertEqual(where, 'At harbor')\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lesson.py").write_text(_LESSON, encoding="utf-8")
            (root / "held.py").write_text(_HELD, encoding="utf-8")
            model = Model()
            probe = Ink("name", "Joel")
            first = cycle(root, model, probe)
            second = cycle(root, model, probe)
            (root / "more.py").write_text(extra, encoding="utf-8")
            third = cycle(root, model, probe)
        forms = [first["form"], second["form"], third["form"]]
        self.assertEqual(classify(forms[:2]), "stable")
        self.assertEqual(classify(forms), "drifting")
        self.assertEqual(third["form"]["templates"],
                         ["At {place}", "Hello {name}"])
        self.assertEqual(third["form"]["held"], "Hello Joel")
        self.assertIn("more.py", third["form"]["indexed"])
        self.assertIn("held.py", third["form"]["unmarked"])

    def test_oscillation_is_reported_as_a_cycle(self):
        forms = [_form(["A"]), _form(["B"]), _form(["A"])]
        self.assertEqual(classify(forms), "oscillating")
        self.assertEqual(period_of(forms), 2)

    def test_a_repeated_wrong_observation_is_blocked(self):
        wrong = _form(["Hello {name}"], passed=False, held=None)
        self.assertEqual(classify([wrong, wrong]), "blocked")

    def test_a_failed_then_passing_render_is_improving(self):
        forms = [_form(["Hello {name}"], passed=False, held=None),
                 _form(["Hello {name}"])]
        self.assertEqual(classify(forms), "improving")

    def test_a_changed_observation_is_drifting(self):
        forms = [_form(["Hello {name}"]), _form(["Hello {person}"])]
        self.assertEqual(classify(forms), "drifting")

    def test_an_extra_copy_each_cycle_is_a_fixed_point(self):
        self.assertEqual(reproduction([1, 2, 3]), "self-reproducing")
        self.assertIsNone(reproduction([1, 1]))

    def test_absence_after_a_rebuild_is_not_a_rewrite(self):
        notes = departures({"gone.py", "still.py"}, {"still.py"}, set())
        kinds = {note["name"]: note["kind"] for note in notes}
        self.assertEqual(kinds["gone.py"], "not-reabsorbed")
        self.assertEqual(kinds["still.py"], "removed-by-rewrite")

    def test_whitespace_does_not_move_the_marked_form(self):
        spaced = _LESSON.replace("name = \"Ada\"\n", "name = \"Ada\"\n\n")
        self.assertNotEqual(_LESSON, spaced)
        self.assertEqual(marked_form(_LESSON), marked_form(spaced))


if __name__ == "__main__":
    unittest.main()
