import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from vessel import Budget
from vessel.__main__ import DEFAULT_ROOT, PACKAGE, main, summarize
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

    def test_searches_new_python_comments_in_a_permitted_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            machine = Machine(self.model, (tmp,))
            heap = machine.conversation()
            before, _ = machine.respond(heap, "conversation")
            self.assertEqual(before, "I have nothing nearby for that yet.")

            (Path(tmp) / "notes.py").write_text(
                '# Conversation state stays local to each user.\n'
                'raise RuntimeError("source must not execute")\n',
                encoding="utf-8")
            reply, trace = machine.respond(heap, "conversation")

        self.assertEqual(reply, "Conversation state stays local to each user.")
        self.assertTrue(any(a["producer"] == "read_file"
                            for a in trace.winner["ancestry"]))

    def test_search_does_not_abandon_an_older_file_behind_decoys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a_notes.py").write_text(
                "# Conversation state stays local to each user.\n"
                "def open_heap():\n    pass\n", encoding="utf-8")
            for index in range(18):
                (root / f"z{index:02}.txt").write_text(
                    f"Unrelated page number {index}.", encoding="utf-8")
            machine = Machine(self.model, (tmp,))
            limited, _ = machine.respond(
                machine.conversation(), "conversation",
                Budget(calls=640, patience=96, horizons=1))
            self.assertNotIn("stays local", limited.lower())
            self.assertIn("unrelated", limited.lower())
            reply, trace = machine.respond(machine.conversation(), "conversation")
        self.assertEqual(reply, "Conversation state stays local to each user.")
        self.assertTrue(any(e["kind"] == "horizon" for e in trace.events))
        self.assertIn("widened candidate horizon", summarize(trace))
        self.assertTrue(any(a["producer"] == "read_file"
                            for a in trace.winner["ancestry"]))

    def test_unanticipated_prompt_speaks_from_opened_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "notes.txt").write_text(
                "Harbor bells mark the evening watch.\n", encoding="utf-8")
            (Path(tmp) / "config.json").write_text(
                '{"server": {"port": 8080}}', encoding="utf-8")
            machine = Machine(self.model, (tmp,))
            reply, trace = machine.respond(machine.conversation(), "Hey")
        self.assertEqual(reply, "Harbor bells mark the evening watch.")
        self.assertEqual(self.model.noticed, ())
        producers = [e["capability"] for e in trace.events if e["kind"] == "call"]
        self.assertIn("absorb", producers)
        self.assertIn("seed_live", producers)
        self.assertFalse(any(e["kind"] == "product" and e["producer"] == "start_json"
                             for e in trace.events))
        self.assertTrue(any(a["producer"] == "absorb"
                            for a in trace.winner["ancestry"]))


class CliTest(unittest.TestCase):
    def test_default_chat_root_is_the_package(self):
        self.assertEqual(DEFAULT_ROOT.resolve(), PACKAGE.resolve())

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
