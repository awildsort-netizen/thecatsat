"""Thin entry points. Capabilities and scorers are discovered, not wired here."""
from . import flow
from .compose import Composer, Example
from .flow import Prompt
from .model import Model, fit


def composer(model, *extensions):
    engine = Composer(flow, *extensions, width=4, max_depth=48, max_calls=2000)
    engine.preferences.update(model.preferences)
    return engine


def train(corpus):
    model = fit(corpus)
    engine = composer(model)
    examples = [Example(flow.respond, {"prompt": Prompt(p.user), "model": model}, p.assistant) for p in model.pairs]
    report = engine.learn(examples)
    model.preferences.update(engine.preferences)
    return model, report


def answer(model: Model, prompt: str, *, history=(), extensions=(), heap=None):
    return composer(model, *extensions).explore(flow.respond, {"prompt": Prompt(prompt, tuple(history)), "model": model}, heap=heap)
