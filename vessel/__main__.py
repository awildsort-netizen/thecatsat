"""Minimal CLI: train a model from samples, then chat through the medium."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compose import Trace
from .groove import carve
from .learn import train
from .machine import Machine
from .model import Model

PACKAGE = Path(__file__).parent
DEFAULT_MODEL = Path(".vessel/machine.json")
DEFAULT_ROOT = PACKAGE


def summarize(trace: Trace) -> str:
    lines = [f"goal={trace.goal} scope={trace.scope} counters={trace.counters}"]
    regions = [e for e in trace.events if e["kind"] == "product"
               and e.get("role") in ("region", "fileref")]
    if regions:
        lines.append("discovered: " + ", ".join(
            e["value"] for e in regions[:8]))
    widened = [e for e in trace.events if e["kind"] == "horizon"]
    if widened:
        lines.append("widened candidate horizon: " + ", ".join(
            f"window {e['window'] + 1} (size {e['size']})" for e in widened))
    calls = [e for e in trace.events if e["kind"] == "call"]
    lines.append("route: " + " -> ".join(
        dict.fromkeys(e["capability"] for e in calls)))
    if trace.winner:
        w = trace.winner
        lines.append(f"winner: ident={w['ident']} producer={w['producer']} "
                     f"regions={w['regions']} score={w['score']}")
        lines.append(f"because: {w['reason']}")
        lines.append("ancestry: " + " <- ".join(
            f"{a['role']}#{a['ident']}" for a in w["ancestry"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vessel", description="Train a model, then talk with it.")
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="learn from a corpus directory")
    training.add_argument("corpus", nargs="?", metavar="CORPUS",
                          default=str(PACKAGE / "samples"),
                          help="directory of conversations and documents "
                               f"(default: {PACKAGE / 'samples'})")
    training.add_argument("-m", "--model", default=str(DEFAULT_MODEL),
                          metavar="FILE",
                          help=f"model file to write (default: {DEFAULT_MODEL})")
    training.add_argument("-s", "--seed", type=int, default=7,
                          help="deterministic training seed (default: 7)")

    chat = commands.add_parser("chat", help="talk with a trained model")
    chat.add_argument("prompt", nargs="*",
                      help="one-shot prompt; omit to talk in a loop")
    chat.add_argument("-m", "--model", default=str(DEFAULT_MODEL),
                      metavar="FILE",
                      help=f"trained model to read (default: {DEFAULT_MODEL})")
    chat.add_argument("-r", "--root", action="append", default=[],
                      metavar="DIR",
                      help="world root to read; repeatable "
                           "(default: the vessel package)")
    chat.add_argument("-t", "--trace", nargs="?", const="-", default=None,
                      metavar="FILE",
                      help="print the journey to stderr, or write the "
                           "full JSON trace to FILE")

    args = parser.parse_args(argv)

    if args.command == "train":
        model = train(args.corpus, seed=args.seed)
        model.save(args.model)
        print(f"trained {model.trained_rows} exchanges, "
              f"{len(model.transitions)} transitions, "
              f"{len(model.credit)} learned affinities")
        print(f"saved {args.model}")
        lane = carve(model.credit)
        if lane is not None:
            carved = Path(args.model).parent / "groove.py"
            carved.write_text(lane.source, encoding="utf-8")
            print(f"carved {len(lane.table)} grooves into {carved}")
        return 0

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"no model at {model_path}; run: python3 -m vessel train",
              file=sys.stderr)
        return 1
    roots = tuple(args.root) or (str(DEFAULT_ROOT),)
    machine = Machine(Model.load(model_path), roots)
    heap = machine.conversation()

    def turn(text: str) -> None:
        reply, trace = machine.respond(heap, text)
        print(reply)
        if args.trace == "-":
            print(summarize(trace), file=sys.stderr)
        elif args.trace:
            Path(args.trace).write_text(json.dumps(trace.as_dict(), indent=1),
                                        encoding="utf-8")
        turn.last = trace                                   # type: ignore

    if args.prompt:
        turn(" ".join(args.prompt))
        return 0
    print("vessel: /why explains the previous reply, /quit leaves")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/quit":
            return 0
        if text == "/why":
            last = getattr(turn, "last", None)
            print(summarize(last) if last else "nothing yet")
            continue
        turn(text)


if __name__ == "__main__":
    raise SystemExit(main())
