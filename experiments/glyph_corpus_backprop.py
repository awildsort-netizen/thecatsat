"""Backpropagate raster error into shared Potrace control points, gated by MDL."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from experiments.scaled_glyph_probe import (
    HEIGHT, PAPER, TRAIN_SIZE, WIDTH, bits, element, features, fit_transforms,
    glyph_tiles, outline, render_rgba, specimen, svg,
)

TRAIN = (("CAT", 48), ("ACT", 48), ("CAT", 32), ("ACT", 60), ("CAT", 72))
TEST = (("TAC", 36), ("CTA", 44), ("ATC", 54), ("TCA", 66), ("TAC", 88))


class Contour:
    def __init__(self, markup):
        self.path = ET.fromstring(markup)
        tokens = iter(re.findall(r"[A-Za-z]|-?\d+", self.path.attrib["d"]))
        self.commands, points, samples, loops = [], [], [], []
        current = start = None
        command = None
        for token in tokens:
            if token.isalpha():
                command = token
                if command.lower() == "z":
                    samples.extend(self.line(current, start))
                    loops.append(len(samples))
                    self.commands.append(("Z", ()))
                    current = start
                    continue
                token = next(tokens)
            count = {"m": 1, "l": 1, "c": 3}[command.lower()]
            coords = np.array([int(token), *(int(next(tokens)) for _ in range(2*count-1))])
            coords = coords.reshape(-1, 2)
            if command.islower():
                coords += points[current]
            indices = tuple(range(len(points), len(points) + count))
            points.extend(coords)
            self.commands.append((command.upper(), indices))
            if command.lower() == "m":
                start = indices[0]
                command = "l" if command.islower() else "L"
            elif count == 1:
                samples.extend(self.line(current, indices[0]))
            else:
                for t in np.arange(24) / 24:
                    u = 1 - t
                    samples.append(dict(zip((current, *indices), (u**3, 3*u*u*t, 3*u*t*t, t**3))))
            current = indices[-1]
        self.points = np.array(points, dtype=float)
        self.matrix = np.zeros((len(samples), len(points)))
        for i, weights in enumerate(samples):
            for j, weight in weights.items():
                self.matrix[i, j] = weight
        self.loops = loops
        self.height = float(re.search(r"translate\([^,]+,([^)]+)", self.path.attrib["transform"])[1])

    @staticmethod
    def line(start, end):
        if start == end:
            return [{start: 1}]
        return [{start: 1-t, end: t} for t in np.arange(24) / 24]

    def markup(self, points):
        path = ET.Element("path", self.path.attrib)
        path.set("d", " ".join(command + " ".join(str(int(v)) for v in points[list(ids)].ravel())
                               for command, ids in self.commands))
        return ET.tostring(path, encoding="unicode")


def shared(paths):
    return element("defs", *(element("g", path, id=f"g{i}") for i, path in enumerate(paths)))


def measure(target, library, layers):
    markup = svg(PAPER, library, *layers, width=WIDTH, height=HEIGHT)
    pixels = render_rgba(markup, WIDTH, HEIGHT)[..., :3]
    delta = target.astype(np.int16) - pixels
    residual = int((5 + ((2 * np.abs(delta) - (delta < 0)) >> 4)).sum())
    return {"program_bits": bits("".join(layers)), "residual_bits": residual,
            "rmse": float(np.sqrt(np.mean(delta.astype(float)**2)))}, markup


def layers_for(params, size, slope):
    stroke = stroke_attributes(size, slope)
    return [element("use", href=f"#g{g}", transform=f"translate({x:g} {y:g}) scale({sx:g} {sy:g})",
                    **stroke) for g, x, y, sx, sy in params]


def stroke_attributes(size, slope):
    width = round(slope * (size / TRAIN_SIZE - 1), 2)
    if not width:
        return {}
    return {"stroke": "black" if width > 0 else "white", "stroke-width": f"{10*abs(width):.4g}"}


def gradient(contour, points, params, target, size, slope):
    _, left, top, sx, sy = params
    scale = np.array([sx, -sy]) / 10
    vertices = (contour.matrix @ points) * scale + [left, top + contour.height*sy]
    x0, y0 = np.maximum(np.floor(vertices.min(axis=0)).astype(int) - 4, 0)
    x1, y1 = np.minimum(np.ceil(vertices.max(axis=0)).astype(int) + 4, [WIDTH, HEIGHT])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    grid = np.column_stack((xx.ravel(), yy.ravel())) + .5
    inside = np.zeros(len(grid), dtype=bool)
    for loop in np.split(vertices, contour.loops[:-1]):
        for (ax, ay), (bx, by) in zip(loop, np.roll(loop, -1, axis=0)):
            if ay != by:
                inside ^= ((ay > grid[:, 1]) != (by > grid[:, 1])) & (
                    grid[:, 0] < ax + (grid[:, 1]-ay)*(bx-ax)/(by-ay))
    distance, nearest = cKDTree(vertices).query(grid)
    sign = np.where(inside, 1, -1)
    stroke_shift = slope * (size / TRAIN_SIZE - 1) * (sx + sy) / 4
    ink = expit((sign * distance + stroke_shift) / .65)
    truth = 1 - target[y0:y1, x0:x1, 0].ravel() / 255
    # Reverse-mode derivative through signed distance and Bézier sampling.
    adjoint = 2 * (ink-truth) * ink * (1-ink) / .65
    unit = (vertices[nearest] - grid) / np.maximum(distance[:, None], 1e-9)
    sample_grad = np.zeros_like(vertices)
    np.add.at(sample_grad, nearest, (adjoint * sign)[:, None] * unit)
    return contour.matrix.T @ sample_grad * scale, float(np.sum(adjoint)) * (size / TRAIN_SIZE - 1) * (sx + sy) / 4


def run():
    out = Path("artifacts/glyph-corpus-backprop")
    out.mkdir(parents=True, exist_ok=True)
    tiles = tuple(tile for _, tile, _, _ in glyph_tiles(specimen("CAT", TRAIN_SIZE)))
    signatures = np.stack([features(tile) for tile in tiles])
    paths = tuple(map(outline, tiles))
    contours = tuple(map(Contour, paths))

    def prepare(item):
        word, size = item
        target = specimen(word, size)
        params, independent = [], []
        for _, tile, x, y in glyph_tiles(target):
            glyph = int(np.argmin(np.mean((signatures-features(tile))**2, axis=(1, 2))))
            ratio = size / TRAIN_SIZE
            params.append((glyph, int(x), int(y), round(ratio, 2), round(ratio, 2)))
            independent.append(element("g", outline(tile), transform=f"translate({x} {y})"))
        return word, size, target, params, independent

    training = list(map(prepare, TRAIN))
    original = shared(paths)

    def fit(record, library, slope, initial):
        _, size, target, _, _ = record
        return fit_transforms(target, library, initial,
                              use_attributes=lambda _: stroke_attributes(size, slope),
                              return_parameters=True)[1]

    with ThreadPoolExecutor(max_workers=5) as executor:
        params = list(executor.map(lambda r: fit(r, original, 0, r[3]), training))

    def training_cost(library, slope, placements):
        total = bits(library) + (bits(f"stroke-slope:{slope:g}") if slope else 0)
        for (_, size, target, _, _), p in zip(training, placements, strict=True):
            row, _ = measure(target, library, layers_for(p, size, slope))
            total += row["program_bits"] + row["residual_bits"]
        return total

    points = tuple(contour.points for contour in contours)
    base = training_cost(original, 0, params)

    def refine(points, library, slope, placements, stroke_rule):
        cost = training_cost(library, slope, placements)
        history = [cost]
        for _ in range(8):
            grads = [np.zeros_like(p) for p in points]
            stroke_grad = 0
            for (_, size, target, _, _), occurrences in zip(training, placements, strict=True):
                for p in occurrences:
                    g = p[0]
                    dp, ds = gradient(contours[g], points[g], p, target, size, slope)
                    grads[g] += dp
                    stroke_grad += ds
            norm = max(np.max(np.abs(g)) for g in grads)
            if norm == 0:
                break
            accepted = None
            for step in (12, 6, 3, 1):
                trial = tuple(np.rint(p-step*g/norm) for p, g in zip(points, grads, strict=True))
                trial_library = shared([c.markup(p) for c, p in zip(contours, trial, strict=True)])
                trial_slopes = (slope, round(slope - np.sign(stroke_grad)*step/20, 2)) if stroke_rule else (0,)
                for trial_slope in trial_slopes:
                    for trial_points, defs in ((trial, trial_library), (points, library)):
                        trial_cost = training_cost(defs, trial_slope, placements)
                        if trial_cost < (accepted[0] if accepted else cost):
                            accepted = trial_cost, trial_points, defs, trial_slope
            if accepted is None:
                break
            cost, points, library, slope = accepted
            history.append(cost)
        return points, library, slope, history

    refined_points, refined, _, refined_history = refine(points, original, 0, params, False)
    with ThreadPoolExecutor(max_workers=5) as executor:
        refitted = list(executor.map(lambda pair: fit(pair[0], refined, 0, pair[1]),
                                     zip(training, params, strict=True)))
    if training_cost(refined, 0, refitted) < refined_history[-1]:
        params = refitted
        refined_history.append(training_cost(refined, 0, params))
    _, stroke, slope, stroke_history = refine(refined_points, refined, 0, params, True)
    variants = (("original", original, 0), ("refined", refined, 0), ("stroke_rule", stroke, slope))
    for name, library, _ in variants:
        (out / f"{name}-library.svg").write_text(svg(library, width=WIDTH, height=HEIGHT))

    # Only now render and inspect held-out specimens.
    test = list(map(prepare, TEST))
    rows = [{"word": r[0], "size": r[1], "glyph_ids": [p[0] for p in r[3]]} for r in test]
    totals = {}
    for name, library, rule in (*variants, ("independent", "", 0)):
        if library:
            with ThreadPoolExecutor(max_workers=5) as executor:
                fitted = list(executor.map(lambda r: fit(r, library, rule, r[3]), test))
        else:
            fitted = [None] * len(test)
        for r, p, row in zip(test, fitted, rows, strict=True):
            word, size, target, _, independent = r
            row[name], markup = measure(target, library, layers_for(p, size, rule) if library else independent)
            (out / f"{name}-{word}-{size}.svg").write_text(markup)
        ledger = {key: sum(row[name][key] for row in rows) for key in ("program_bits", "residual_bits")}
        ledger["library_bits"] = bits(library) + (bits(f"stroke-slope:{rule:g}") if rule else 0)
        totals[name] = dict(ledger, total_bits=sum(ledger.values()))
    result = dict(training=TRAIN, training_mdl=dict(original=base, refined=refined_history,
                  stroke_rule=stroke_history), stroke_slope=slope, holdout=rows, totals=totals)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    run()
