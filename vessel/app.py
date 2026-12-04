"""Thin entry points. Capabilities and scorers are discovered, not wired here."""
from dataclasses import replace
from . import flow
from .compose import Composer, Example
from .flow import Request
from .model import Model, fit
from . import world
from . import formatflow, formatfile, structured


def composer(model, *extensions):
    if model.ranking_schema != 2:
        raise ValueError("This snapshot uses an earlier scoring schema; retrain it before using this build")
    if model.memory is None:
        raise ValueError("This snapshot has no learned context policy; retrain it before using this build")
    engine = Composer(flow, world, formatflow, formatfile, structured, *extensions,
                      width=2, max_depth=512, max_calls=4096, horizon=16, max_seconds=8.)
    engine.preferences.update(model.preferences)
    return engine


def train(corpus):
    model = fit(corpus)
    # Replay already-provided teaching material. Live discovery belongs to an
    # explicitly permitted interaction, rather than re-reading every root for
    # each conversation example. The returned model retains its configured roots.
    teaching = replace(model, roots=())
    engine = composer(teaching)
    examples = [Example(flow.respond, {"request": Request(p.user, p.history), "model": teaching}, p.assistant) for p in model.pairs]
    report = engine.learn(examples)
    model.preferences.update({key: value / max(1, len(examples)) for key, value in engine.preferences.items()})
    return model, report


def answer(model: Model, prompt: str, *, history=(), extensions=(), heap=None):
    return composer(model, *extensions).explore(flow.respond, {"request": Request(prompt, tuple(history)), "model": model}, heap=heap)
