"""Learn whether a bounded byte prefix affords a text interpretation.

Filename and extension are absent from the model interface. Measurements and
available codecs are authored mechanisms; logistic weights are fitted from
explicit labelled byte examples. Recognition is evidence, not a guarantee that
the rest of a file decodes, is safe, or contains useful conversational material.
No file is opened, discovered, imported or executed here.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass
import math
import random


_MAX_SAMPLE = 65536


@dataclass(frozen=True)
class TextExample:
    data: bytes
    text: bool


@dataclass(frozen=True)
class Component:
    name: str
    value: float
    weight: float
    contribution: float


@dataclass(frozen=True)
class Interpretation:
    encoding: str
    decodable: bool
    probability: float
    components: tuple[Component, ...]


@dataclass(frozen=True)
class Recognition:
    probability: float
    encoding: str | None
    sample_bytes: int
    truncated: bool
    components: tuple[Component, ...]
    candidates: tuple[Interpretation, ...]

    @property
    def is_text(self):
        return self.encoding is not None and self.probability >= .5


@dataclass(frozen=True)
class TextRecognizer:
    weights: dict[str, float]

    def __post_init__(self):
        if not all(math.isfinite(value) for value in self.weights.values()):
            raise ValueError("Recognizer weights must be finite")


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)


def _prefix(data, limit):
    if not 1 <= limit <= _MAX_SAMPLE:
        raise ValueError("Recognition sample limit must be between 1 and 65536 bytes")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Recognition requires bytes, not a path")
    # Slice the buffer before conversion or decoding. No iteration or feature
    # measurement traverses the entire supplied object.
    return bytes(memoryview(data)[:limit])


def _encodings(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16", "utf-8"
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", "utf-8"
    return ("utf-8",)


def _decode(data, encoding):
    try:
        # A scout prefix may end midway through a codepoint. Final full-file
        # validation belongs to the separate bounded reader, not this scout.
        decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        return decoder.decode(data, final=False), True
    except (UnicodeError, LookupError):
        return "", False


def _measure(data, encoding):
    decoded, feasible = _decode(data, encoding)
    _, utf8 = _decode(data, "utf-8")
    byte_count, character_count = max(1, len(data)), max(1, len(decoded))
    printable = sum(character.isprintable() or character in "\n\r\t" for character in decoded)
    controls = sum((ord(character) < 32 and character not in "\n\r\t") or 127 <= ord(character) < 160 for character in decoded)
    return {
        "bias": 1., "decodable": float(feasible), "valid_utf8": float(utf8),
        "decoded_printable": printable / character_count,
        "decoded_controls": controls / character_count,
        "ascii_printable": sum(32 <= byte <= 126 or byte in (9, 10, 13) for byte in data) / byte_count,
        "raw_controls": sum(byte < 32 and byte not in (9, 10, 13) for byte in data) / byte_count,
        "nul_fraction": data.count(b"\0") / byte_count,
        "contains_nul": float(b"\0" in data),
        "high_byte_fraction": sum(byte >= 128 for byte in data) / byte_count,
        "bom": float(data.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf"))),
    }, feasible


def teaching_examples() -> tuple[TextExample, ...]:
    """Explicit byte-level teaching data, separate from conversation corpora.

    These are labelled demonstrations, not preset coefficients or filename
    rules. Callers may replace or extend them and fit a different recognizer.
    """
    positive = (
        b"The small river turns beneath a wooden bridge.\n",
        b"Measure the sample, compare the result, and record what changed.\n",
        b"def square(value):\n    return value * value\n",
        b'{"name": "Lumen", "count": 17, "ready": true}\n',
        b"name,value\nalpha,17\nbeta,23\n",
        b"# Observations\n\nA new sentence has appeared.\n",
        "Crème brûlée, mañana, naïve façade.\n".encode("utf-8"),
        "庭の花が咲いています。 夜空には星があります。\n".encode("utf-8"),
        "Маленькая лодка плывёт по реке.\n".encode("utf-8"),
        "Clouds drift past the moon. 🌙✨\n".encode("utf-8"),
        "A different alphabet: λ, δ, Ω.\n".encode("utf-8-sig"),
        "A quiet garden in the evening.\n".encode("utf-16"),
        b"\xfe\xff" + "Another note beside the window.\n".encode("utf-16-be"),
        "The number is 42; the label is violet.\n".encode("utf-16"),
        b"\tcolumn one\tcolumn two\nfirst\tsecond\n",
    )
    rng = random.Random(19)
    negative = (
        bytes(range(256)), bytes(reversed(range(256))),
        bytes(rng.randrange(256) for _ in range(512)),
        b"\0" * 256,
        bytes(range(1, 9)) * 24,
        b"\x7f\x80\x81\x82\x83\x84" * 32,
        b"\x89PNG\r\n\x1a\n" + bytes(range(256)),
        b"PK\x03\x04\x14\x00\x00\x00" + bytes(range(255, -1, -1)),
        b"\x7fELF\x02\x01\x01\x00" + b"\0\x02\x04\x06" * 64,
        b"SQLite format 3\x00" + b"\0" * 256,
        b"Mostly readable characters contain an embedded\0binary boundary.",
        b"Header\n" + b"\x01\x02\x03\x04" * 24,
        b"\xff\xfe" + b"\0" * 200,
        b"\xfe\xff" + b"\0\x01\0\x02\0\x03" * 32,
        b"\xff\xfe\xff\xfe\xff\xfe\xff\xfe",
    )
    return tuple(TextExample(data, True) for data in positive) + tuple(TextExample(data, False) for data in negative)


def fit(examples: tuple[TextExample, ...], seed: int = 7, epochs: int = 160) -> TextRecognizer:
    """Fit logistic evidence weights; no immutable semantic text decision rule."""
    if not examples or not 1 <= epochs <= 2000:
        raise ValueError("Recognizer needs examples and a finite positive epoch budget")
    observations = []
    for example in examples:
        if type(example.text) is not bool:
            raise TypeError("Text teaching labels must be booleans")
        data = _prefix(example.data, 4096)
        measurements, _ = _measure(data, _encodings(data)[0])
        observations.append((measurements, float(example.text)))
    weights = {}
    rng = random.Random(seed)
    for epoch in range(epochs):
        rng.shuffle(observations)
        rate = .2 / (1 + epoch / 50)
        for measurements, desired in observations:
            probability = _sigmoid(sum(weights.get(name, 0) * value for name, value in measurements.items()))
            error = desired - probability
            for name, value in measurements.items():
                old = weights.get(name, 0)
                weights[name] = old + rate * (error * value - .001 * old)
    return TextRecognizer(weights)


def recognize(data: bytes, recognizer: TextRecognizer, limit: int = 4096) -> Recognition:
    """Return explainable learned evidence from a prefix; never open a path."""
    prefix = _prefix(data, limit)
    candidates = []
    for encoding in _encodings(prefix):
        measurements, feasible = _measure(prefix, encoding)
        components = tuple(Component(name, value, recognizer.weights.get(name, 0),
                                     value * recognizer.weights.get(name, 0))
                           for name, value in sorted(measurements.items()))
        probability = _sigmoid(sum(component.contribution for component in components))
        candidates.append(Interpretation(encoding, feasible, probability, components))
    feasible = [candidate for candidate in candidates if candidate.decodable]
    best = max(feasible or candidates, key=lambda candidate: candidate.probability)
    return Recognition(best.probability, best.encoding if best.decodable else None,
                       len(prefix), len(data) > len(prefix), best.components, tuple(candidates))
