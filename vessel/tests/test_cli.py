"""Live read permissions do not require training on the granted directories."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vessel.__main__ import main
from vessel.corpus import Corpus, Document
from vessel.model import fit, save, load


class ChatRootTests(unittest.TestCase):
    def test_roots_apply_only_to_live_session_without_retraining_or_model_write(self):
        model = fit(Corpus((Document("small.txt", "A small teaching world."),), (), ()))
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder)/"first", Path(folder)/"second"
            first.mkdir(); second.mkdir()
            snapshot = Path(folder)/"model.json"
            save(model, snapshot)
            before = snapshot.read_bytes()
            received = []
            class Result:
                value = "A session response."
                def choose(self):
                    return self
            def answer(situated, prompt, **kwargs):
                received.append(situated.roots)
                return Result()
            with patch("vessel.__main__.train", side_effect=AssertionError("Read permission must not retrain")), \
                 patch("vessel.__main__.answer", side_effect=answer), redirect_stdout(io.StringIO()):
                status = main(["chat", "a prompt", "-m", str(snapshot), "-r", str(first), "--root", str(second)])
            self.assertEqual(status, 0)
            self.assertEqual(received, [(str(first.resolve()), str(second.resolve()))])
            self.assertEqual(snapshot.read_bytes(), before)

    def test_non_directory_and_symlink_roots_fail_before_chatting(self):
        model = fit(Corpus((Document("small.txt", "A small teaching world."),), (), ()))
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder)/"model.json"
            save(model, snapshot)
            link = Path(folder)/"link"
            link.symlink_to(folder, target_is_directory=True)
            for root in (snapshot, link):
                with self.subTest(root=root), patch("vessel.__main__.answer") as answer, redirect_stderr(io.StringIO()):
                    self.assertEqual(main(["chat", "question", "-m", str(snapshot), "--root", str(root)]), 2)
                    answer.assert_not_called()

    def test_earlier_score_snapshot_requires_explicit_retraining(self):
        model = fit(Corpus((Document("small.txt", "A small teaching world."),), (), ()))
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder)/"model.json"
            save(replace(model, ranking_schema=1), snapshot)
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main(["chat", "hello", "-m", str(snapshot)]), 2)
            self.assertIn("retrain", errors.getvalue())
            self.assertEqual(load(snapshot).ranking_schema, 1)


if __name__ == "__main__":
    unittest.main()
