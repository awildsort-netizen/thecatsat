import unittest

from vessel import Budget, Heap, Missing, Stalled, compose, discover
from . import toyland as toy

CAPS, CONSTS = discover(toy)


def kitchen(*values):
    heap = Heap("kitchen")
    for value in values:
        heap.add(value, type(value).__name__.lower())
    return heap


class NewParameterTest(unittest.TestCase):
    """Criteria 1 and 17: a function can gain a scalar parameter and receive
    a suitable value from evidence alone; no registry or call sites change."""

    def test_string_parameter_filled_from_module_constant(self):
        out = compose(toy.Card, kitchen(toy.Flour(300), toy.Water(200)),
                      CAPS, CONSTS)
        self.assertIn("hello from toyland", out.value.text)
        self.assertIn("bread", out.value.text)

    def test_heap_string_outweighs_distant_constant(self):
        heap = kitchen(toy.Flour(300), toy.Water(200))
        heap.add("good evening", "greeting")
        out = compose(toy.Card, heap, CAPS, CONSTS)
        self.assertIn("good evening", out.value.text)


class AlternativesTest(unittest.TestCase):
    """Criterion 2: compatible implementations are explorable alternatives;
    learned credit, not a factory, influences the choice."""

    def test_credit_steers_between_bakeries(self):
        for favored, flavor in (("bake_sweet", "sweet"),
                                ("bake_rustic", "rustic")):
            out = compose(toy.Bread, kitchen(toy.Flour(1), toy.Water(1)),
                          CAPS, CONSTS, credit={favored: 1.5})
            self.assertTrue(out.value.label.startswith(flavor),
                            (favored, out.value.label))
            self.assertEqual(out.entity.producer, favored)


class NilNonNilTest(unittest.TestCase):
    """Criterion 3: optional wiring resolved from general evidence."""

    def test_absent_optional_binds_none(self):
        out = compose(toy.Note, kitchen(), CAPS, CONSTS)
        self.assertEqual(out.value.text, "empty shelf")

    def test_present_value_outweighs_absence(self):
        out = compose(toy.Note, kitchen(toy.Spice("sage")), CAPS, CONSTS)
        self.assertEqual(out.value.text, "jar of sage")


class HeapShapesBehaviorTest(unittest.TestCase):
    """Criteria 4 and 5: what has been provided is tantamount to what can
    happen, with no central dispatcher to modify."""

    def test_adding_an_object_unlocks_a_composition(self):
        heap = kitchen(toy.Water(100))
        with self.assertRaises(Missing):
            compose(toy.Bread, heap, CAPS, CONSTS)
        heap.add(toy.Flour(400), "flour")
        out = compose(toy.Bread, heap, CAPS, CONSTS)
        self.assertIn("plain", out.value.label)

    def test_same_functions_different_heaps_different_behavior(self):
        sage = compose(toy.Note, kitchen(toy.Spice("sage")), CAPS, CONSTS)
        mint = compose(toy.Note, kitchen(toy.Spice("mint")), CAPS, CONSTS)
        bare = compose(toy.Note, kitchen(), CAPS, CONSTS)
        self.assertEqual({sage.value.text, mint.value.text, bare.value.text},
                         {"jar of sage", "jar of mint", "empty shelf"})


class LoopTest(unittest.TestCase):
    """Criteria 9 and 10: iteration emerges from heap evolution; only a
    genuinely non-progressing repetition is stalled."""

    def test_growth_loop_emerges_without_written_loop(self):
        out = compose(toy.Crop, kitchen(toy.Pile(1)), CAPS, CONSTS)
        self.assertEqual(out.value.amount, 50)
        grows = [e for e in out.trace.events
                 if e["kind"] == "call" and e["capability"] == "grow"]
        self.assertGreaterEqual(len(grows), 4)

    def test_identical_repetition_is_stalled_not_looping_forever(self):
        spin_only = tuple(c for c in CAPS if c.name == "spin")
        with self.assertRaises(Stalled) as caught:
            compose(toy.Crop, kitchen(toy.Wheel(4)), spin_only, CONSTS)
        self.assertGreaterEqual(
            caught.exception.trace.counters["no_information"], 1)


class BoundedExplorationTest(unittest.TestCase):
    """Criterion 15: candidates are considered without enumerating the
    whole composition space."""

    def test_horizon_bounds_candidates_per_parameter(self):
        heap = kitchen(toy.Flour(10), toy.Water(10))
        for i in range(40):
            heap.add(toy.Spice(f"spice{i}"), f"spice{i}")
        budget = Budget()
        out = compose(toy.Card, heap, CAPS, CONSTS, budget=budget)
        self.assertLessEqual(out.trace.counters["widest"],
                             budget.horizon + len(CONSTS) + 1)
        self.assertLess(out.trace.counters["widest"], 40)
        self.assertLessEqual(out.trace.counters["calls"], budget.calls)

    def test_focused_region_can_bring_an_older_candidate_into_horizon(self):
        describe = tuple(c for c in CAPS if c.name == "describe_shelf")

        def scene():
            heap = Heap("garden")
            heap.add(toy.Spice("sage"), "spice", regions={"garden"})
            for _ in range(5):
                heap.add(toy.Spice("dill"), "spice")
            heap.add("sage", "prompt", regions={"garden"})
            return heap

        ordinary = compose(toy.Note, scene(), describe, (),
                           budget=Budget(horizon=2, patience=0))
        local = compose(toy.Note, scene(), describe, (),
                        budget=Budget(horizon=2, patience=0, locality=True))
        self.assertEqual(ordinary.value.text, "jar of dill")
        self.assertEqual(local.value.text, "jar of sage")
        self.assertLessEqual(local.trace.counters["widest"], 2)


class CueDiscoveryTest(unittest.TestCase):
    """No declared capabilities at all: the composer finds them from the
    modules that define what is on the heap and what is sought."""

    def test_compose_with_no_capability_list(self):
        out = compose(toy.Crop, kitchen(toy.Pile(1)))
        self.assertEqual(out.value.amount, 50)

    def test_module_constants_arrive_through_the_same_cue(self):
        out = compose(toy.Card, kitchen(toy.Flour(300), toy.Water(200)))
        self.assertIn("hello from toyland", out.value.text)


class ResultNotRouteTest(unittest.TestCase):
    """Criterion 14: different journeys may validly reach the result; assert
    the destination, never the exact trace."""

    def test_result_stable_under_rearranged_heap(self):
        a = kitchen(toy.Flour(2), toy.Water(3), toy.Spice("dill"))
        b = kitchen(toy.Spice("dill"), toy.Water(3), toy.Flour(2))
        out_a = compose(toy.Dough, a, CAPS, CONSTS)
        out_b = compose(toy.Dough, b, CAPS, CONSTS)
        self.assertEqual(out_a.value.grams, out_b.value.grams)


if __name__ == "__main__":
    unittest.main()
