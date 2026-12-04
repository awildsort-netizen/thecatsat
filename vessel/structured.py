"""Local decoded-object regions afford further compositions and response data.

There is no request parser or format-name switch here. A native value must have
been produced by a compatible reader; each interaction exposes one local level.
"""
from dataclasses import dataclass

from .compose import Fit, Evidence
from .flow import Draft, Prompt
from .model import Model
from .world import DocumentView
from .formatflow import Native
from . import rank


@dataclass(frozen=True)
class ObjectRegion:
    value: object
    path: tuple[str, ...]
    source: str
    sources: tuple[str, ...]


def root(native: Native, view: DocumentView) -> ObjectRegion:
    if view.document is None or native.source != view.document.text:
        raise ValueError("A decoded object needs its matching file observation")
    return ObjectRegion(native.value, (), native.source, (view.document.path,) + view.trail)


def members(region: ObjectRegion) -> tuple[ObjectRegion, ...]:
    if isinstance(region.value, dict):
        items = region.value.items()
    elif isinstance(region.value, list):
        items = enumerate(region.value)
    else:
        raise ValueError("This object has no child region")
    return tuple(ObjectRegion(value, region.path + (str(key),), region.source, region.sources)
                 for key, value in items)


def _text(region):
    value = str(region.value)
    return ".".join(region.path) + ": " + value if region.path else value


def describe(region: ObjectRegion) -> Draft:
    return Draft(_text(region), region.sources, region.source)


def region_fit(fit: Fit) -> Evidence:
    if not isinstance(fit.value, ObjectRegion):
        return Evidence(0, "not a decoded object region")
    model, prompt = fit.context.find(Model), fit.context.find(Prompt)
    if not isinstance(model, Model) or not isinstance(prompt, Prompt):
        return Evidence(0, "no conversation context for decoded data")
    measurements = rank.features(model.pairs, prompt.text, prompt.history, _text(fit.value),
                                 model.language, model.rules, fit.value.source, ledger=prompt.ledger)
    return Evidence(rank.score(model.ranking, measurements), rank.describe(model.ranking, measurements))
