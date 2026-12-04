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


if __name__ == "__main__":
    unittest.main()
