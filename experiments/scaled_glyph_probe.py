"""Test frozen raster-derived outlines at held-out sizes."""
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from PIL import Image

import subprocess
from xml.sax.saxutils import escape, quoteattr

WIDTH, HEIGHT = 360, 110
TRAIN_SIZE = 48
SIZES = (32, 40, 60, 72, 88)
def command(*args, data=None):
    return subprocess.run(args, input=data, capture_output=True, check=True).stdout

def element(tag, *children, **attributes):
    """Serialize an SVG element with trusted markup children and quoted attributes."""
    markup = "".join(
        f" {name}={quoteattr(str(value))}" for name, value in attributes.items()
    )
    if children:
        return f"<{tag}{markup}>{''.join(children)}</{tag}>"
    return f"<{tag}{markup}/>"


def svg(*elements, width, height):
    return element("svg", "".join(elements), xmlns="http://www.w3.org/2000/svg",
                   width=width, height=height)


def rectangle(width, radius=0, fill="#000000", *, x=4, y=8, height=48):
    return element("rect", x=x, y=y, width=width, height=height, rx=radius, fill=fill)

def text(content, x, y, *, family="sans-serif", size=12, weight="normal",
         style="normal", fill="#000000", anchor="start"):
    """Place a text run at baseline (x, y), using fonts available to the SVG renderer."""
    attributes = {
        "x": x,
        "y": y,
        "font-family": family,
        "font-size": size,
        "font-weight": weight,
        "font-style": style,
        "fill": fill,
        "text-anchor": anchor,
    }
    return element("text", escape(content), **attributes)

def glyph_tiles(rgb):
    ink = 255 - rgb[..., 0]
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        top = rows[0]
        tile = ink[top:rows[-1] + 1, left:right]
        yield (tile.shape, tile.tobytes()), tile, left, top

def trace(mask, **style):
    height, width = mask.shape
    pgm = f"P5\n{width} {height}\n255\n".encode() + np.where(mask, 0, 255).astype("uint8").tobytes()
    svg = ET.fromstring(command("potrace", "-s", "-t", "3", "-o", "-", "-", data=pgm))
    group = svg.find("{*}g")
    paths = group.findall("{*}path") if group is not None else []
    return ET.Element("path", d=" ".join(path.get("d") for path in paths),
                      transform=group.get("transform") if group is not None else "", **style)

def render_rgba(markup, width, height):
    png = command("rsvg-convert", data=markup.encode())
    pixels = np.asarray(Image.open(BytesIO(png)).convert("RGBA"))
    return pixels.reshape(height, width, 4)


PAPER = rectangle(WIDTH, fill="white", x=0, y=0, height=HEIGHT)


def specimen(word, size):
    glyphs = [text(char, 12 + 112*i, 94, family="Helvetica Neue", size=size)
              for i, char in enumerate(word)]
    return render_rgba(svg(PAPER, *glyphs, width=WIDTH, height=HEIGHT),
                       WIDTH, HEIGHT)[..., :3]


def outline(tile):
    return ET.tostring(trace(tile >= 128, fill="black"), encoding="unicode")


def features(tile):
    # Compare occupancy on a common grid, using no character labels.
    y = np.linspace(0, tile.shape[0] - 1, 24).round().astype(int)
    x = np.linspace(0, tile.shape[1] - 1, 24).round().astype(int)
    return tile[np.ix_(y, x)].astype(float) / 255


def bitmap(tile, name):
    paths = []
    for coverage in np.unique(tile[tile > 0]):
        y, x = np.where(tile == coverage)
        path = "".join(f"M{a} {b}h1v1h-1z" for a, b in zip(x, y))
        paths.append(element("path", d=path, opacity=f"{int(coverage)/255:.8f}"))
    return element("g", *paths, id=name)


def bits(markup):
    return 8 * len(zlib.compress(markup.encode(), level=9)) if markup else 0


def fit_transforms(target, library, initial, *, use_attributes=None, return_parameters=False):
    """Coordinate descent on the actual compressed program and RGB residual."""
    def evaluate(parameters):
        layers = [element("use", href=f"#g{glyph}",
                          transform=f"translate({x:g} {y:g}) scale({sx:g} {sy:g})",
                          **(use_attributes(glyph) if use_attributes else {}))
                  for glyph, x, y, sx, sy in parameters]
        markup = svg(PAPER, library, *layers, width=WIDTH, height=HEIGHT)
        # Score the same librsvg raster as the final comparison. Decode PNG
        # directly to avoid starting a second process for every trial.
        png = command("rsvg-convert", data=markup.encode())
        pixels = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
        delta = target.astype(np.int16) - pixels
        residual = (5 + ((2 * np.abs(delta) - (delta < 0)) >> 4)).sum()
        return bits("".join(layers)) + int(residual), layers

    parameters = [list(values) for values in initial]
    best, layers = evaluate(parameters)
    for translation, scale in ((4, .16), (2, .08), (1, .04), (.5, .02), (.25, .01)):
        while True:
            previous = best
            for values in parameters:
                for axis, step in enumerate((translation, translation, scale, scale), 1):
                    original = selected = values[axis]
                    for sign in (-1, 1):
                        values[axis] = round(original + sign * step, 2)
                        if axis >= 3 and values[axis] <= 0:
                            continue
                        cost, trial = evaluate(parameters)
                        if cost < best:
                            best, layers, selected = cost, trial, values[axis]
                    values[axis] = selected
            if previous == best:
                break
    return (layers, parameters) if return_parameters else layers


def run():
    out = Path("artifacts/scaled-glyph-bezier-comparison")
    out.mkdir(parents=True, exist_ok=True)
    training = {}
    anchors = {}
    for word in ("CAT", "ACT"):
        for i, (key, tile, left, top) in enumerate(glyph_tiles(specimen(word, TRAIN_SIZE))):
            training.setdefault(key, tile)
            anchors.setdefault(key, (left - (12 + 112*i), top - 94))
    frozen = tuple(training.values())
    assert len(frozen) == 3
    offsets = tuple(anchors.values())
    outlines = tuple(outline(tile) for tile in frozen)
    library = element("defs", *(element("g", path, id=f"g{i}")
                                for i, path in enumerate(outlines)))
    (out / "outline-library.svg").write_text(svg(library, width=WIDTH, height=HEIGHT))
    signatures = np.stack([features(tile) for tile in frozen])
    # An exact-match codec can send a literal on a miss, or decline its library.
    bitmap_library = element("defs", *(bitmap(tile, f"b{i}") for i, tile in enumerate(frozen)))
    affine_library = element("defs", *(bitmap(tile, f"g{i}") for i, tile in enumerate(frozen)))
    rows, panels = [], []
    for size in SIZES:
        target = specimen("TAC", size)
        initial, independent, exact = [], [], []
        ids = []
        hits = 0
        for i, (key, tile, left, top) in enumerate(glyph_tiles(target)):
            glyph = int(np.argmin(np.mean((signatures - features(tile))**2, axis=(1, 2))))
            ids.append(glyph)
            # Seed from nominal size and specimen layout, without target bounds.
            ratio = size / TRAIN_SIZE
            dx, dy = offsets[glyph]
            initial.append((glyph, round(12 + 112*i + dx*ratio, 2),
                            round(94 + dy*ratio, 2), round(ratio, 2), round(ratio, 2)))
            independent.append(element("g", outline(tile), transform=f"translate({left} {top})"))
            if key in training:
                hits += 1
                exact.append(element("use", href=f"#b{list(training).index(key)}", x=left, y=top))
            else:
                exact.append(element("g", bitmap(tile, f"literal{i}"),
                                     transform=f"translate({left} {top})"))
        uses = fit_transforms(target, library, initial)
        bitmap_uses = fit_transforms(target, affine_library, initial)
        panels.append([target])
        row = {"size": size, "glyph_ids": ids, "exact_dictionary_hits": hits}
        for name, defs, layers in (
            ("affine_bitmap", affine_library, bitmap_uses),
            ("scaled", library, uses),
            ("independent", "", independent),
            ("exact_bitmap", bitmap_library if hits else "", exact),
        ):
            body = "".join(layers)
            markup = svg(PAPER, defs, body, width=WIDTH, height=HEIGHT)
            rendered = render_rgba(markup, WIDTH, HEIGHT)[..., :3]
            delta = target.astype(np.int16) - rendered
            zigzag = 2 * np.abs(delta) - (delta < 0)
            residual = int((5 + (zigzag >> 4)).sum())
            row[name] = dict(program_bits=bits(body), residual_bits=residual,
                             rmse=float(np.sqrt(np.mean(delta.astype(float)**2))))
            (out / f"{name}-{size}.svg").write_text(markup)
            if name != "exact_bitmap":
                panels[-1].append(rendered)
            if name == "exact_bitmap":
                assert not delta.any()
        rows.append(row)

    totals = {}
    for name, shared in (("scaled", library), ("affine_bitmap", affine_library),
                         ("independent", ""), ("exact_bitmap", "")):
        model = sum(row[name]["program_bits"] for row in rows)
        residual = sum(row[name]["residual_bits"] for row in rows)
        totals[name] = dict(library_bits=bits(shared), program_bits=model,
                            residual_bits=residual, total_bits=bits(shared) + model + residual)
    bitmap_cost = bits(bitmap_library)
    if any(row["exact_dictionary_hits"] for row in rows):
        totals["exact_bitmap"]["library_bits"] = bitmap_cost
        totals["exact_bitmap"]["total_bits"] += bitmap_cost
    result = dict(training_size=TRAIN_SIZE, rows=rows, totals=totals,
                  frozen_bitmap_library_bits=bitmap_cost,
                  exact_bitmap_total_if_library_charged=(
                      totals["exact_bitmap"]["program_bits"]
                      + totals["exact_bitmap"]["residual_bits"] + bitmap_cost
                  ))
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    Image.fromarray(np.concatenate([np.concatenate(row, axis=1) for row in panels])).save(
        out / "comparison.png"
    )
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    run()
