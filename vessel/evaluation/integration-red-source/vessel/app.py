"""Thin entry points. Capabilities and scorers are discovered, not wired here."""
from . import flow
from .compose import Composer, Example
from .flow import Request
from .model import Model, fit
from . import world


def composer(model, *extensions):
    if model.ranking_schema != 2:
        raise ValueError("This snapshot uses an earlier scoring schema; retrain it before using this build")
    if model.memory is None:
        raise ValueError("This snapshot has no learned context policy; retrain it before using this build")
    engine = Composer(flow, world, *extensions, width=4, max_depth=48, max_calls=2000)
    engine.preferences.update(model.preferences)
    return engine


def train(corpus):
    model = fit(corpus)
    engine = composer(model)
    examples = [Example(flow.respond, {"request": Request(p.user, p.history), "model": model}, p.assistant) for p in model.pairs]
    report = engine.learn(examples)
    model.preferences.update({key: value / max(1, len(examples)) for key, value in engine.preferences.items()})
    return model, report


def answer(model: Model, prompt: str, *, history=(), extensions=(), heap=None):
    return composer(model, *extensions).explore(flow.respond, {"request": Request(prompt, tuple(history)), "model": model}, heap=heap)
