import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from vessel.__main__ import main, summarize
from vessel.learn import train
from vessel.machine import Machine

SAMPLES = Path(__file__).parent.parent / "samples"


class MachineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train(SAMPLES)

    def machine(self) -> Machine:
        return Machine(self.model, (str(SAMPLES / "world"),))

    def test_conversations_do_not_leak(self):
        machine = self.machine()
        first, second = machine.conversation(), machine.conversation()
        machine.respond(first, "tell me about the garden")
        base = {e.role for e in second.live()}
        self.assertNotIn("prompt", base)
        self.assertLessEqual(len(second.live()), 2)

    def test_multi_turn_conversation_moves_on(self):
        machine = self.machine()
        heap = machine.conversation()
        first, _ = machine.respond(heap, "what is rosemary")
        second, _ = machine.respond(heap, "what is compost")
        self.assertIn("rosemary", first.lower())
        self.assertIn("compost", second.lower())
        self.assertNotEqual(first, second)

    def test_trace_explains_the_journey(self):
        """Criterion 16: discovered regions, candidates, scores, heap
        changes, rejections and the winner's reason are all visible."""
        machine = self.machine()
        reply, trace = machine.respond(machine.conversation(),
                                       "how often does halley return")
        self.assertIn("halley", reply.lower())
        kinds = {e["kind"] for e in trace.events}
        self.assertLessEqual({"round", "call", "product"}, kinds)
        self.assertTrue(any(e["kind"] == "product" and e["role"] == "region"
                            for e in trace.events))
        call = next(e for e in trace.events if e["kind"] == "call")
        self.assertIn("score", call["bindings"][0])
        self.assertIn("parts", call["bindings"][0]["score"])
        self.assertTrue(trace.winner)
        self.assertIn("reason", trace.winner)
        self.assertIn("ancestry", trace.winner)
        serialized = trace.as_dict()
        self.assertIn("counters", serialized)
        text = summarize(trace)
        self.assertIn("winner", text)


class CliTest(unittest.TestCase):
    def test_train_then_chat_one_shot(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = str(Path(tmp) / "model.json")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["train", str(SAMPLES), "-m", model_path])
            self.assertEqual(code, 0)
            self.assertIn("trained", out.getvalue())

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["chat", "hello", "there", "-m", model_path,
                             "-r", str(SAMPLES / "world")])
            self.assertEqual(code, 0)
            self.assertIn("hello", out.getvalue().lower())

    def test_chat_without_model_fails_gently(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["chat", "hi", "-m", "/nonexistent/model.json"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
