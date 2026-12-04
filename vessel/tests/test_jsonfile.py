"""Outcomes when a requested JSON object starts in a permitted file region."""
from pathlib import Path
import tempfile
import unittest

from vessel import jsonfile, jsonlang, jsonread, world
from vessel.compose import Missing


class JSONFileTests(unittest.TestCase):
    def read(self, root, relative):
        root = root.resolve()
        engine = jsonread._reader(world, jsonfile)
        engine.max_depth, engine.max_calls = 2048, 8192
        return engine.explore(jsonlang.ParsedJSON, {
            "world": world.World((str(root),)),
            "file": world.FileRegion(str(root), relative),
        }, stop=lambda _: True)

    def test_unfamiliar_file_extension_yields_nested_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weather.record").write_text(
                '{"station":"Caldera","samples":[3,-7.5,null],"ready":true}', encoding="utf-8")
            search = self.read(root, "weather.record")
            self.assertEqual(search.choose().value.value,
                             {"station": "Caldera", "samples": [3, -7.5, None], "ready": True})
            observations = [node.value for node in search.nodes if isinstance(node.value, world.DocumentView)]
            self.assertTrue(any(view.recognition and view.recognition.is_text for view in observations))

    def test_binary_and_non_json_text_do_not_become_structured_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in (("binary.record", b"\x00\x01\x02\xff"), ("text.record", b"unstructured prose")):
                (root / name).write_bytes(data)
                with self.subTest(name=name), self.assertRaises(Missing):
                    self.read(root, name).choose()

    def test_file_observation_stays_inside_roots_and_rejects_links(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            target = Path(outside) / "data.record"
            target.write_text('{"outside":true}', encoding="utf-8")
            (root / "linked.record").symlink_to(target)
            for name in ("linked.record", "../data.record"):
                with self.subTest(name=name), self.assertRaises(Missing):
                    self.read(root, name).choose()


if __name__ == "__main__":
    unittest.main()
