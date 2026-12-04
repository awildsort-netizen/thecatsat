import tempfile
import unittest
from pathlib import Path

from vessel.learn import train
from vessel.machine import Machine

SAMPLES = Path(__file__).parent.parent / "samples"

PAGE = ("Rosemary survives on winter rain alone. "
        "Clay soil drowns rosemary roots quietly.")


def build(root: Path, layout: dict) -> None:
    for name, content in layout.items():
        target = root / name
        if isinstance(content, dict):
            target.mkdir()
            build(target, content)
        else:
            target.write_text(content)


class TransferTest(unittest.TestCase):
    """Criterion 13: navigation learned in one world transfers to a
    reorganized world where replaying any stored route would fail."""

    @classmethod
    def setUpClass(cls):
        cls.model = train(SAMPLES)

    def ask(self, root: str, prompt: str) -> tuple[str, object]:
        machine = Machine(self.model, (root,))
        return machine.respond(machine.conversation(), prompt)

    def test_moved_artifact_is_still_found(self):
        prompt = "does clay soil suit rosemary"
        with tempfile.TemporaryDirectory() as first_world:
            build(Path(first_world), {"plants": {"rosemary_notes.txt": PAGE}})
            before, _ = self.ask(first_world, prompt)
        self.assertIn("clay soil", before.lower())

        # The old world is gone; the artifact lives somewhere new, among
        # decoys, under names never seen during the first journey.
        with tempfile.TemporaryDirectory() as second_world:
            build(Path(second_world), {
                "scrapbook": {
                    "weather.txt": "Rain falls sideways in autumn storms.",
                    "dry_garden": {"about_the_rosemary_bush.txt": PAGE},
                },
                "stones": {"granite.txt": "Granite rests and says nothing."},
            })
            self.assertFalse(
                (Path(second_world) / "plants" / "rosemary_notes.txt").exists())
            after, trace = self.ask(second_world, prompt)
        self.assertIn("clay soil", after.lower())
        self.assertIn("rosemary", after.lower())
        # The journey went through the new world, not a remembered path.
        read = [e for e in trace.events
                if e["kind"] == "call" and e["capability"] == "read_file"]
        self.assertTrue(read)

    def test_extended_world_with_decoys_does_not_mislead(self):
        with tempfile.TemporaryDirectory() as world:
            build(Path(world), {
                "a": {"granite.txt": "Granite rests and says nothing."},
                "b": {"clouds.txt": "Clouds pile up over the ridge."},
                "c": {"herbs.txt": PAGE},
            })
            reply, _ = self.ask(world, "does clay soil suit rosemary")
        self.assertIn("rosemary", reply.lower())


if __name__ == "__main__":
    unittest.main()
