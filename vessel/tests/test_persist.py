import json as trusted
import os
import tempfile
import unittest
from pathlib import Path

from vessel import Budget, Heap, compose
from vessel.json.write import Observation, ToWrite, _equivalent
from vessel.learn import calibrate, observe_exchange, rehearse_writing, train
from vessel.machine import Machine
from vessel.model import Model
from vessel.persist import _snapshot, cold_read, warm_cycle, write_snapshot

SAMPLES = Path(__file__).parent.parent / "samples"


def _small_model() -> Model:
    """A real, trained model — small enough for a fast warm cycle."""
    model = Model(seed=3)
    observe_exchange(model, "what do tides do",
                     "tides rise and fall with the moon.")
    observe_exchange(model, "where do boats rest",
                     "boats rest in the harbor at dusk.")
    calibrate(model)
    rehearse_writing(model)
    return model


class WarmSelfPersistenceTest(unittest.TestCase):
    """Warm self-persistence: the snapshot travels out through the composed
    writer and back through the composed reader; the reconstructed state is
    semantically equal and immediately usable. Trusted persistence stays the
    default; this is the experimental path beside it."""

    def test_warm_cycle_is_semantically_lossless(self):
        model = _small_model()
        self.assertTrue(model.credit, "the model must carry learned state")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            report = warm_cycle(model, path, credit=model.credit)
            self.assertTrue(report["equal"])
            # the observation on disk is valid JSON (external oracle)
            self.assertEqual(
                sorted(trusted.loads(path.read_text(encoding="utf-8"))),
                sorted(model.__dict__))
        self.assertGreater(report["wrote"]["counters"]["products"], 20)
        self.assertGreater(report["read"]["counters"]["products"], 20)

    def test_the_reconstructed_state_activates(self):
        model = _small_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            rebuilt = warm_cycle(model, path, credit=model.credit)["model"]
        machine = Machine(rebuilt)
        reply, trace = machine.respond(machine.conversation(),
                                       "what do tides do")
        self.assertIn("tides", reply.lower())
        self.assertIsNotNone(trace.winner)

    def test_writing_never_risks_the_previous_snapshot(self):
        model = _small_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            path.write_text("precious", encoding="utf-8")
            write_snapshot(model, path, credit=model.credit)
            self.assertNotIn("precious", path.read_text(encoding="utf-8"))
            self.assertFalse(list(Path(tmp).glob("*.part")),
                             "no scratch file is left behind")


class ColdSelfReadTest(unittest.TestCase):
    """The untrained self-read: a minimal seed reads the snapshot before the
    affinities it contains are active, the result is verified externally,
    and only then do the reconstructed affinities navigate."""

    def test_the_vessel_reads_its_credentials_before_using_them(self):
        model = _small_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            write_snapshot(model, path, credit=model.credit)

            # 1-2. read from a minimal seed: no learned credit is active.
            rebuilt, report = cold_read(path)
            self.assertFalse(report["credit_active"])
            self.assertEqual(report["counters"]["groove"], 0,
                             "no carved path may carry the cold read")

            # 3. verify externally against the trusted oracle.
            self.assertTrue(_equivalent(
                _snapshot(rebuilt),
                trusted.loads(path.read_text(encoding="utf-8"))))

        # 4-5. introduce the reconstructed affinities into an active heap
        # and navigate with them: the same kind of writing journey now rides
        # carved grooves that only the recovered credit can explain.
        heap = Heap("navigation")
        heap.add(ToWrite({"tide": {"low": 2, "high": 11}}, "tides.json"),
                 "request")
        out = compose(Observation, heap, credit=rebuilt.credit,
                      budget=Budget(calls=512))
        self.assertTrue(_equivalent(
            trusted.loads(out.value.text), {"tide": {"low": 2, "high": 11}}))
        self.assertGreater(out.trace.counters["groove"], 0,
                           "the recovered affinities should carve the way")


@unittest.skipUnless(os.environ.get("VESSEL_SLOW"),
                     "set VESSEL_SLOW=1 for the full-snapshot experiment")
class FullSnapshotExperimentTest(unittest.TestCase):
    """The complete samples-trained snapshot through the composed cycle,
    with measurements recorded beside the other run artifacts."""

    def test_full_warm_cycle_and_record_measurements(self):
        model = train(SAMPLES)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "machine.json"
            report = warm_cycle(model, path, credit=model.credit)
        self.assertTrue(report["equal"])
        measured = {
            "snapshot_bytes": report["wrote"]["bytes"],
            "write": {k: v for k, v in report["wrote"].items()
                      if k != "trace"},
            "read": {k: v for k, v in report["read"].items()
                     if k != "trace"},
            "credit_entries": len(model.credit),
            "semantically_equal": report["equal"],
        }
        target = Path(__file__).parent.parent / "run" / "persistence.json"
        target.write_text(trusted.dumps(measured, indent=1, sort_keys=True),
                          encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
