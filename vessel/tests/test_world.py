"""Outcomes for a lazy filesystem medium; no prescribed application sequence."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vessel import Composer, Missing
from vessel import world


class WorldTests(unittest.TestCase):
    def test_text_recognition_uses_bytes_instead_of_filename_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "observation.unfamiliar").write_text("A text observation without a known suffix.", encoding="utf-8")
            situated = world.World((str(root),))
            selected = world.FileRegion(situated.roots[0], "observation.unfamiliar")
            text = world.document(selected, situated)
            self.assertIsNotNone(text.document)
            self.assertEqual(text.document.material, text.document.text)
            self.assertTrue(text.recognition.is_text)
            (root / "observation.unfamiliar").write_bytes(bytes(range(256)))
            binary = world.document(selected, situated)
            self.assertIsNone(binary.document)
            self.assertFalse(binary.recognition.is_text)
    def test_configuration_and_metadata_do_not_read_file_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "rosemary.txt").write_text("Rosemary likes sunshine.")
            with patch("vessel.world.os.scandir", wraps=os.scandir) as scan, patch("vessel.world.os.fdopen", wraps=os.fdopen) as content:
                situated = world.World((folder,))
                self.assertFalse(scan.called)
                self.assertFalse(content.called)
                region = Composer(world).solve(world.FileRegion, {"world": situated, "compass": world.Compass("rosemary")}, stop=lambda _: True)
                self.assertEqual(region.relative, "rosemary.txt")
                self.assertFalse(content.called)

    def test_fresh_file_changes_reachable_fact_without_code_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "old.txt").write_text("The observatory opens at dusk.")
            engine = Composer(world, max_depth=12)
            context = {"world": world.World((folder,)), "compass": world.Compass("skylark")}
            # Neutral permitted material remains reachable. Affinity ranks
            # interactions; it no longer bans observations without a match.
            old = engine.solve(world.DocumentView, context, stop=lambda _: True)
            self.assertNotIn("Skylark", old.document.text)
            (root / "skylark.txt").write_text("The new telescope is named Skylark.")
            context["world"] = world.World((folder,))
            view = engine.solve(world.DocumentView, context, stop=lambda _: True)
            self.assertEqual(view.document.text, "The new telescope is named Skylark.")
            self.assertFalse(view.errors)
            self.assertTrue(any("skylark.txt" in event for event in view.trail))

    def test_compass_changes_local_choice_with_identical_functions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "alpha.txt").write_text("Alpha contains amber.")
            (root / "beta.txt").write_text("Beta contains bronze.")
            engine = Composer(world)
            situated = world.World((folder,))
            first = engine.solve(world.DocumentView, {"world": situated, "compass": world.Compass("which object", {"alpha": 3., "beta": 1.})}, stop=lambda _: True)
            second = engine.solve(world.DocumentView, {"world": situated, "compass": world.Compass("which object", {"alpha": 1., "beta": 3.})}, stop=lambda _: True)
            self.assertIn("amber", first.document.text)
            self.assertIn("bronze", second.document.text)

    def test_far_nested_and_linked_regions_are_not_read(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "root"
            root.mkdir()
            (root / "rosemary.txt").write_text("Rosemary prefers sunlight.")
            (root / "archive").mkdir()
            (root / "archive" / "unreadable.txt").write_text("Far content.")
            (parent / "outside.txt").write_text("Outside content.")
            (root / "rosemary-link.txt").symlink_to(parent / "outside.txt")
            (root / "linked").symlink_to(parent, target_is_directory=True)
            with patch("vessel.world.os.open", wraps=os.open) as opened:
                view = Composer(world).solve(world.DocumentView,
                    {"world": world.World((str(root),)), "compass": world.Compass("rosemary")}, stop=lambda _: True)
            self.assertEqual(view.document.text, "Rosemary prefers sunlight.")
            calls = [str(call.args[0]) for call in opened.call_args_list]
            # Nearby metadata may be observed during exploration. Stop at the
            # preferred result before unrelated file CONTENTS are read.
            self.assertNotIn("unreadable.txt", calls)
            self.assertNotIn("linked", calls)
            self.assertNotIn("rosemary-link.txt", calls)
            self.assertNotIn(str(parent / "outside.txt"), calls)

    def test_depth_and_entry_horizon_bound_metadata_work(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for number in range(20):
                (root / f"note{number}.txt").write_text(str(number))
            situated = world.World((folder,), world.Policy(max_entries=5))
            listing = Composer(world).solve(world.DirectoryListing,
                {"world": situated, "compass": world.Compass("note")}, stop=lambda _: True)
            self.assertLessEqual(len(listing.files) + len(listing.directories), 5)
            self.assertTrue(listing.truncated)

    def test_a_deeper_file_stays_outside_the_current_horizon(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "garden").mkdir()
            (root / "garden" / "deeper.txt").write_text("Still elsewhere.")
            situated = world.World((folder,), world.Policy(max_depth=1))
            with patch("vessel.world.os.open", wraps=os.open) as opened:
                with self.assertRaises(Missing):
                    Composer(world).solve(world.DocumentView,
                        {"world": situated, "compass": world.Compass("garden deeper")})
            self.assertNotIn("deeper.txt", [str(call.args[0]) for call in opened.call_args_list])

    def test_configured_root_regions_can_have_different_affinity(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / name for name in ("alpha", "beta")]
            for root in roots:
                root.mkdir()
                (root / "notes.txt").write_text("Material from " + root.name)
            view = Composer(world).solve(world.DocumentView,
                {"world": world.World(tuple(map(str, roots))), "compass": world.Compass("beta notes")}, stop=lambda _: True)
            self.assertEqual(view.document.text, "Material from beta")
            self.assertEqual(view.region.root, str(roots[1].resolve()))

    def test_sensitive_and_binary_content_is_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "secret.txt").write_text("Sensitive.")
            (root / ".env").write_text("Sensitive.")
            (root / "binary.txt").write_bytes(b"a\0b")
            (root / "invalid.txt").write_bytes(b"\xff")
            (root / "safe.txt").write_text("Permitted material is still available.")
            situated = world.World((folder,))
            engine = Composer(world)
            region = engine.solve(world.FileRegion, {"world": situated, "compass": world.Compass("secret")}, stop=lambda _: True)
            self.assertIn(region.relative, {"binary.txt", "invalid.txt", "safe.txt"})
            for name in ("binary.txt", "invalid.txt"):
                view = engine.solve(world.DocumentView,
                    {"world": situated, "file": world.FileRegion(situated.roots[0], name),
                     "compass": world.Compass(name)}, stop=lambda _: True)
                self.assertIsNone(view.document)
                self.assertTrue(view.errors)

    def test_missing_unreadable_and_oversized_files_have_bounded_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "note.txt"
            path.write_text("x" * 100)
            situated = world.World((folder,), world.Policy(max_bytes=16))
            region = world.FileRegion(situated.roots[0], "note.txt")
            engine = Composer(world)
            context = {"world": situated, "file": region, "compass": world.Compass("note")}
            big = engine.solve(world.DocumentView, context, stop=lambda _: True)
            self.assertIsNone(big.document)
            self.assertLessEqual(big.bytes_read, 17)
            self.assertIn("byte horizon", str(big.errors))
            path.unlink()
            missing = engine.solve(world.DocumentView, context, stop=lambda _: True)
            self.assertIsNone(missing.document)
            self.assertIn("FileNotFoundError", str(missing.errors))
            with patch("vessel.world.os.open", side_effect=PermissionError("denied")):
                unreadable = engine.solve(world.DocumentView, context, stop=lambda _: True)
            self.assertIsNone(unreadable.document)
            self.assertIn("PermissionError", str(unreadable.errors))

    def test_forged_outside_region_and_symlink_root_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            root = parent / "root"
            root.mkdir()
            (parent / "outside.txt").write_text("Outside.")
            linked = parent / "linked"
            linked.symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                world.World((str(linked),))
            situated = world.World((str(root),))
            forged = world.FileRegion(situated.roots[0], "../outside.txt")
            view = Composer(world).solve(world.DocumentView,
                {"world": situated, "file": forged}, stop=lambda _: True)
            self.assertIsNone(view.document)
            self.assertIn("root boundary", str(view.errors))

    def test_enumeration_exposes_neutral_roots_and_children_without_a_picker(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / name for name in ("alpha", "beta")]
            for root in roots:
                root.mkdir()
                (root / "plain.txt").write_text("A permitted observation.")
                (root / "ordinary").mkdir()
            situated = world.World(tuple(map(str, roots)))
            regions = world.enter(situated)
            self.assertEqual({region.root for region in regions}, set(situated.roots))
            listing = world.browse(regions[0], situated)
            self.assertEqual({region.relative for region in world.child_directory(listing)}, {"ordinary"})
            self.assertEqual({region.relative for region in world.child_file(listing)}, {"plain.txt"})

    def test_a_neutral_directory_can_expose_a_previously_unavailable_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "ordinary_cell_91").mkdir()
            (root / "ordinary_cell_91" / "record.unfamiliar").write_text("A new reachable observation.")
            view = Composer(world, max_depth=24, max_calls=200).solve(world.DocumentView,
                {"world": world.World((folder,)), "compass": world.Compass("unmatched question")}, stop=lambda _: True)
            self.assertEqual(view.document.text, "A new reachable observation.")
            self.assertEqual(view.region.relative, "ordinary_cell_91/record.unfamiliar")

    def test_later_metadata_pages_remain_reachable_after_excluded_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(9):
                (root / (".hidden" + str(index))).write_text("Not exposed.")
            (root / "target.txt").write_text("The later observation is reachable.")
            real_scan = os.scandir
            class OrderedPage:
                def __init__(self, descriptor):
                    with real_scan(descriptor) as entries:
                        self.entries = sorted(entries, key=lambda entry: entry.name)
                def __enter__(self):
                    return iter(self.entries)
                def __exit__(self, *args):
                    return False
            with patch("vessel.world.os.scandir", side_effect=OrderedPage):
                situated = world.World((folder,), world.Policy(max_entries=4, max_pages=4))
                view = Composer(world, max_depth=32, max_calls=300).solve(world.DocumentView,
                    {"world": situated, "compass": world.Compass("target")}, stop=lambda _: True)
                self.assertEqual(view.document.text, "The later observation is reachable.")
                self.assertTrue(any("page:" in event for event in view.trail))
                bounded = world.World((folder,), world.Policy(max_entries=4, max_pages=2))
                with self.assertRaises(Missing):
                    Composer(world, max_depth=32, max_calls=200).solve(world.DocumentView,
                        {"world": bounded, "compass": world.Compass("target")}, stop=lambda _: True)

    def test_page_horizon_and_depth_limits_bound_observation_work(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(12):
                (root / ("entry" + str(index))).write_text("Observed only as metadata.")
            situated = world.World((folder,), world.Policy(max_entries=3, max_pages=2))
            listing = world.browse(world.enter(situated)[0], situated)
            page = world.next_page(listing, situated)
            self.assertEqual(page.offset, 3)
            self.assertEqual(page.page, 1)
            second = world.browse(page, situated)
            self.assertLessEqual(len(second.files), 3)
            with self.assertRaises(ValueError):
                world.next_page(second, situated)
            with self.assertRaises(ValueError):
                world.Policy(max_pages=0)


if __name__ == "__main__":
    unittest.main()
