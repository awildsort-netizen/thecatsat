"""python -m vessel train ROOT...; python -m vessel chat [PROMPT]."""
import argparse
import json
from pathlib import Path
import sys

from .app import answer, train
from .compose import Missing, Ambiguous
from .corpus import read
from .model import load, save
from .heap import Heap


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vessel", description="A local, file-trained composition machine.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", aliases=["t"], help="index roots and learn from conversation JSONL")
    training.add_argument("roots", nargs="+", type=Path, help="permitted text directories (never scanned outside these roots)")
    training.add_argument("-m", "--model", type=Path, default=Path(".vessel/model.json"), help="JSON snapshot (default: .vessel/model.json)")
    training.add_argument("-x", "--exclude", action="append", default=[], help="additional path/name glob to exclude")
    chat = commands.add_parser("chat", aliases=["c"], help="answer a prompt or start an interactive chat")
    chat.add_argument("prompt", nargs="?", help="omit for interactive mode; /quit exits")
    chat.add_argument("-m", "--model", type=Path, default=Path(".vessel/model.json"), help="trained JSON snapshot (default: .vessel/model.json)")
    chat.add_argument("-t", "--trace", action="store_true", help="show candidate routes, scores, re-entry and stopping events")
    args = parser.parse_args(argv)
    try:
        if args.command in ("train", "t"):
            corpus = read(args.roots, exclude=args.exclude)
            model, report = train(corpus)
            if not model.documents:
                raise ValueError("No readable training documents")
            save(model, args.model)
            print(f"Saved {len(model.documents)} documents, {len(model.pairs)} conversation examples to {args.model}")
            print(f"Example replays: {sum(r['exact'] > 0 for r in report)}/{len(report)} have an exact candidate; skipped {len(corpus.skipped)} files")
            for reason in corpus.skipped[:5]:
                print(reason, file=sys.stderr)
            return 0
        model = load(args.model)
        history = []
        heap = Heap()
        while True:
            try:
                prompt = args.prompt if args.prompt is not None else input("you> ")
            except EOFError:
                break
            if prompt.strip() == "/quit":
                break
            if not prompt.strip():
                if args.prompt is not None:
                    raise ValueError("Prompt must not be empty")
                continue
            result = answer(model, prompt, history=history, heap=heap)
            if args.trace:
                print(json.dumps(result.explain(), indent=2, ensure_ascii=False))
            reply = result.choose().value
            print(reply if args.prompt is not None else "vessel> " + reply)
            history.extend((prompt, reply))
            if args.prompt is not None:
                break
        return 0
    except (OSError, ValueError, TypeError, KeyError, Missing, Ambiguous) as exc:
        print(f"vessel: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
