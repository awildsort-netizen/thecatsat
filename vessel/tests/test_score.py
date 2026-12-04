import unittest

from vessel import Heap, discover
from vessel.score import Context, proximity
from . import toyland as toy

CAPS, _ = discover(toy)
BLEND = next(c for c in CAPS if c.name == "mix")


class DirectionalProximityTest(unittest.TestCase):
    """Criterion 6: nearness is relative to a prospective interaction; the
    same object is near one parameter and distant from another."""

    def test_same_object_near_one_parameter_far_from_another(self):
        heap = Heap("geometry")
        water = heap.add(toy.Water(100), "water")
        ctx = Context.of(heap)
        toward_water = proximity(water, "water", toy.Water, BLEND, ctx)
        toward_flour = proximity(water, "flour", toy.Flour, BLEND, ctx)
        self.assertGreater(toward_water.total, toward_flour.total)
        parts = dict(toward_water.parts)
        self.assertGreater(parts["name"], dict(toward_flour.parts)["name"])

    def test_score_components_are_retained(self):
        heap = Heap("geometry")
        spice = heap.add(toy.Spice("sage"), "spice")
        score = proximity(spice, "spice", toy.Spice, BLEND, Context.of(heap))
        explained = score.as_dict()
        self.assertIn("parts", explained)
        self.assertEqual(set(dict(score.parts)),
                         {"type", "name", "body", "focus", "region", "kin",
                          "recency", "credit"})


class InheritedLocalityTest(unittest.TestCase):
    """Criterion 7: products inherit locality from inputs and producer, and
    that locality makes the next local interaction likelier."""

    def test_product_inherits_regions_and_comes_nearer(self):
        heap = Heap("farm")
        pile = heap.add(toy.Pile(5), "pile", regions={"farm"})
        crop = heap.derive(toy.Crop(50), "crop", (pile,), "harvest",
                           extra=("toyland",))
        self.assertIn("farm", crop.regions)
        self.assertIn("toyland", crop.regions)

        stranger = heap.add(toy.Crop(50), "crop")
        ctx = Context.of(heap)
        self.assertIn("farm", ctx.focus_regions)
        near = proximity(crop, "crop", toy.Crop, BLEND, ctx)
        far = proximity(stranger, "crop", toy.Crop, BLEND, ctx)
        self.assertGreater(dict(near.parts)["region"],
                           dict(far.parts)["region"])


if __name__ == "__main__":
    unittest.main()
