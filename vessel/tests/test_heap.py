import unittest

from vessel.heap import Heap, fingerprint, terms


class Thing:
    pass


class HeapTest(unittest.TestCase):
    def test_identity_and_provenance(self):
        heap = Heap("h")
        a = heap.add("seed", "seed", regions={"garden"})
        b = heap.derive("sprout", "sprout", (a,), "germinate",
                        extra=("spring",))
        self.assertNotEqual(a.ident, b.ident)
        self.assertEqual(b.parents, (a.ident,))
        self.assertEqual(b.producer, "germinate")
        self.assertEqual(b.regions, frozenset({"garden", "spring"}))
        ancestry = heap.ancestry(b)
        self.assertEqual([e.ident for e in ancestry], [b.ident, a.ident])

    def test_update_supersedes_but_keeps_lineage(self):
        heap = Heap("h")
        old = heap.add("v1", "config")
        new = heap.update(old, "v2")
        live = heap.live()
        self.assertIn(new, live)
        self.assertNotIn(old, live)
        self.assertEqual(new.parents, (old.ident,))
        self.assertEqual(new.role, "config")

    def test_retire_removes_from_the_scene(self):
        heap = Heap("h")
        entity = heap.add("gone", "gone")
        heap.retire(entity)
        self.assertEqual(len(heap.live()), 0)

    def test_knows_detects_no_new_information(self):
        heap = Heap("h")
        heap.add(("a", "b"), "pair")
        self.assertTrue(heap.knows(("a", "b")))
        self.assertFalse(heap.knows(("a", "c")))

    def test_equal_values_in_different_types_stay_distinct(self):
        self.assertNotEqual(fingerprint((1, 2)), fingerprint([1, 2]))

    def test_scopes_are_isolated(self):
        first, second = Heap("one"), Heap("two")
        first.add("private", "note")
        self.assertEqual(len(second.live()), 0)

    def test_terms_split_camel_and_snake(self):
        self.assertEqual(terms("readFile_now"), {"read", "file", "now"})

    def test_nearby_mixes_focused_regions_with_recent_entities(self):
        heap = Heap("h")
        older = heap.add("older", regions={"garden", "herbs"})
        heap.add("decoy one", regions={"elsewhere"})
        recent = heap.add("decoy two", regions={"elsewhere"})
        self.assertEqual(heap.recent(str, 2)[0], recent)
        candidates = heap.nearby(str, 2, frozenset({"garden", "herbs"}))
        self.assertEqual(candidates, [older, recent])
        self.assertEqual(heap.nearby(str, 2, frozenset()), heap.recent(str, 2))
        self.assertEqual(heap.nearby(str, 0, frozenset({"garden"})), [])

    def test_nearby_skips_retired_and_value_incompatible_entities(self):
        heap = Heap("h")
        good = heap.add(["sage"], regions={"garden"})
        retired = heap.add(["mint"], regions={"garden"})
        heap.retire(retired)
        heap.add([1], regions={"garden"})
        self.assertEqual(heap.nearby(list[str], 2, frozenset({"garden"})),
                         [good])


if __name__ == "__main__":
    unittest.main()
