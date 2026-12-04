"""python -m vessel train ROOT...; python -m vessel chat [PROMPT]."""
import argparse
import json
from pathlib import Path
import sys
from dataclasses import replace

from .app import answer, train
from .compose import Missing, Ambiguous
from .corpus import read
from .model import load, save
from .heap import Heap
from .world import World
from .flow import Draft, Prompt


def _why(search):
    if search is None:
        print("No response to inspect yet.")
        return
    chosen = search.choose()
    print("route: " + " → ".join(part.rsplit(".", 1)[-1] for part in chosen.route))
    print(f"score: {chosen.score:.4f}")
    pending, visited, sources = list(search.nodes[chosen.node].parents), set(), []
    selection = None
    while pending and len(visited) < 64:
        index = pending.pop(0)
        if index in visited:
            continue
        visited.add(index)
        node = search.nodes[index]
        if isinstance(node.value, Draft):
            sources.extend(node.value.sources)
        if isinstance(node.value, Prompt) and node.value.selection is not None:
            selection = node.value.selection
        pending.extend(node.parents)
    for source in tuple(dict.fromkeys(sources))[:8]:
        print("source: " + source)
    if not sources:
        print("source: no quoted source recorded")
    if selection is not None:
        print(f"memory: retained episodes {list(selection.retained_indices)}, recalled {selection.chosen_index}")
    for evidence in chosen.evidence:
        print("evidence: " + evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vessel", description="A local, file-trained composition machine.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", aliases=["t"], help="index roots and learn from conversation JSONL")
    training.add_argument("roots", nargs="+", type=Path, help="permitted text directories (never scanned outside these roots)")
    training.add_argument("-m", "--model", type=Path, default=Path(".vessel/model.json"), help="JSON snapshot (default: .vessel/model.json)")
    training.add_argument("-x", "--exclude", action="append", default=[], help="additional path/name glob to exclude")
    chat = commands.add_parser("chat", aliases=["c"], help="answer a prompt or start an interactive chat")
    chat.add_argument("prompt", nargs="?", help="omit for interactive mode; /why explains the last reply; /quit exits")
    chat.add_argument("-m", "--model", type=Path, default=Path(".vessel/model.json"), help="trained JSON snapshot (default: .vessel/model.json)")
    chat.add_argument("-t", "--trace", action="store_true", help="show candidate routes, scores, re-entry and stopping events")
    chat.add_argument("-r", "--root", action="append", type=Path, default=[],
                      help="permit live read-only discovery under this directory; repeat for more roots (default: model roots; no retraining)")
    args = parser.parse_args(argv)
    try:
        if args.command in ("train", "t"):
            corpus = read(args.roots, exclude=args.exclude)
            model, report = train(corpus)
            if not model.documents and model.grammar is None:
                raise ValueError("No readable training documents")
            save(model, args.model)
            print(f"Saved {len(model.documents)} documents, {len(model.pairs)} conversation examples to {args.model}")
            if model.grammar is not None:
                print(f"Learned format conventions from {len(model.grammar_sources)} examples")
            print(f"Example replays: {sum(r['exact'] > 0 for r in report)}/{len(report)} have an exact candidate; skipped {len(corpus.skipped)} files")
            for reason in corpus.skipped[:5]:
                print(reason, file=sys.stderr)
            return 0
        model = load(args.model)
        if args.root:
            permitted = World(tuple(str(path) for path in args.root))
            model = replace(model, roots=permitted.roots)
        history = []
        heap = Heap()
        last = None
        while True:
            try:
                prompt = args.prompt if args.prompt is not None else input("you> ")
            except EOFError:
                break
            if prompt.strip() == "/quit":
                break
            if args.prompt is None and prompt.strip() == "/why":
                _why(last)
                continue
            if not prompt.strip():
                if args.prompt is not None:
                    raise ValueError("Prompt must not be empty")
                continue
            result = answer(model, prompt, history=history, heap=heap)
            last = result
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
