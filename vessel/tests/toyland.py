"""A small module of toy capabilities. Nothing registers anything."""
from dataclasses import dataclass

from vessel.heap import Entity

greeting = "hello from toyland"
oven_heat = 220


@dataclass(frozen=True)
class Flour:
    grams: int


@dataclass(frozen=True)
class Water:
    grams: int


@dataclass(frozen=True)
class Spice:
    name: str


@dataclass(frozen=True)
class Dough:
    grams: int
    note: str


@dataclass(frozen=True)
class Bread:
    label: str


@dataclass(frozen=True)
class Card:
    text: str


@dataclass(frozen=True)
class Note:
    text: str


@dataclass(frozen=True)
class Pile:
    size: int


@dataclass(frozen=True)
class Crop:
    amount: int


@dataclass(frozen=True)
class Wheel:
    spokes: int


def mix(flour: Flour, water: Water) -> Dough:
    return Dough(flour.grams + water.grams, "plain")


def bake_rustic(dough: Dough) -> Bread:
    return Bread("rustic " + dough.note + " bread")


def bake_sweet(dough: Dough) -> Bread:
    return Bread("sweet " + dough.note + " bread")


def stamp(bread: Bread, greeting: str) -> Card:
    return Card(greeting + ": " + bread.label)


def describe_shelf(spice: Spice | None) -> Note:
    return Note("empty shelf" if spice is None else "jar of " + spice.name)


def spark(entity: Entity, tokens: frozenset[str]) -> float:
    """A measure joined only because its signature fits. Sage in focus
    pulls a sage-bearing entity nearer."""
    return 1.0 if "sage" in entity.term_set() & tokens else 0.0


def grow(pile: Pile) -> Pile | None:
    return Pile(pile.size + 1) if pile.size < 5 else None


def harvest(pile: Pile) -> Crop | None:
    return Crop(pile.size * 10) if pile.size >= 5 else None


def spin(wheel: Wheel) -> Wheel:
    return Wheel(wheel.spokes)
