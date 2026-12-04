"""Small reusable, annotated text operations."""
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+(?:['’][\w]+)?|[.!?,;:]", text.lower(), re.UNICODE)


def words(text: str) -> list[str]:
    return re.findall(r"[\w]+(?:['’][\w]+)?", text.lower(), re.UNICODE)


def lexemes(text: str) -> list[str]:
    """Word features include a possessive's base without rewriting the source."""
    tokens = words(text.replace("’", "'"))
    return tokens + [token[:-2] for token in tokens if token.endswith("'s") and len(token) > 2]


def normalize(text: str) -> str:
    return " ".join(words(text))


def capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def pluralize(word: str) -> str:
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + ("es" if word.endswith(("s", "x", "ch", "sh")) else "s")


def ngrams(tokens: list[str], n: int = 2) -> list[tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be positive")
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def frequencies(tokens: list[str]) -> dict[str, int]:
    return dict(Counter(tokens))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def similarity(left: str, right: str) -> float:
    a, b = set(words(left)), set(words(right))
    return len(a & b) / max(1, len(a | b))
