# Corpus-wide glyph refinement

Run from the repository root with Python, NumPy, SciPy, Pillow, Potrace, and
`rsvg-convert`. The reported run used Helvetica Neue. Font substitution and
renderer versions can change the raster targets and bit counts.

```sh
python -m experiments.glyph_corpus_backprop
```

The probe traces three glyphs at 48 px. It fits each training occurrence and
backpropagates raster error through sampled Bézier curves. Quantized updates
must lower the measured training description length, including the compressed
library, occurrence programs, and Rice-coded pixel residuals. The holdout
contains fresh strings and sizes. Its library cost is charged once per variant.

| Frozen library or baseline | Held-out total bits |
| --- | ---: |
| Original | 3,032,335 |
| Refined | 3,012,263 |
| Extra refinement with optional stroke rule | 3,010,288 |
| Independent tracing | 3,030,039 |

The stroke coefficient finished at zero. The extra refinement pass can change
the outlines even when the stroke rule is unused, so the result does not
estimate the benefit of that rule. The run writes libraries, rendered SVG
programs, and a per-specimen ledger to `artifacts/glyph-corpus-backprop/`.
