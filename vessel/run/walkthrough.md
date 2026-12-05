# One prompt, one journey

Prompt: `how often does halley return`, asked of a machine trained on
`samples/` with the sample world as its only root. Raw data: 
[trace.json](trace.json) (regenerate with
`python3 -m vessel chat "how often does halley return" --trace vessel/run/trace.json`).

Reply: **"Halley's comet returns about every seventy six years."**

Counters: 221 calls, 2240 candidate considerations (widest single horizon:
12), 67 rejections, 95 products — 64 of them ridden through a carved groove
— across 28 scored rounds.

## Initial neighborhood

The conversation heap opens with three entities: `model#0` (learned
transitions, affinities, credit), `world#1` (the permitted root), and
`prompt#2`. No capabilities are declared anywhere: the composer reads them
off the modules that define what sits on the heap and what is sought. The
first round's agenda, ordered by promise:

| capability | promise | why |
|---|---|---|
| `tokenize` | 8.819 | one hop from material/draft routes, prompt right here, credited |
| `gates` | 6.555 | opens the world; rehearsal during training taught that this ground is promising |

## Roads considered, in order

1. `tokenize(prompt#2)` → `tokens#3`.
2. `recall(tokens#3, model#0)` → `material#4` — taught sentences pulled in by
   the weak word *does*. A road that exists but points the wrong way.
3. `quote_reply(material#4, tokens#3)` → **rejected**: no lesson sentence
   faces *halley*; the capability returns None — "not applicable here".
4. `gates(world#1)` → `region#5`, then surveys reveal `garden`, `sea`,
   `sky` (`region#6–8`) and their files (`fileref#9–14`) — one neighborhood
   at a time, nothing deeper materialized. The world opens *early* in this
   journey because rehearsal credit raised the whole route's promise.
5. `read_file` works through nearby habitats; prose documents face `glean`,
   and the data-shaped page affords `start_json` → `parse#20`. That product
   comes from a module not yet in the neighborhood, so the neighborhood
   **widens** to `vessel.json.read` and the terrain is resurveyed.
6. Two scored rounds confirm what the learned succession affinities
   predict, and the composer takes the **groove**: ~60 parse steps
   (`take_key → take_string → … → close_object`) ride generated dispatch
   with full provenance and digests, but no per-step scoring.
7. Meanwhile the draft route seeds and extends through learned transitions
   — fluent drift that finishes as `reply#15`-style markov wandering,
   wrong terrain.
8. `glean(document#84, tokens#3)` → `material#85`: one sentence,
   *"Halley's comet returns about every seventy six years."* Its locality
   is inherited from both parents: `['lang', 'world']`.
9. `quote_reply(material#85, tokens#3)` → `reply#86`.

## Heap changes

95 products entered the medium: tokens, lesson material, drafts, replies,
regions, filerefs, documents, world material, and a long ridden trail of
parse states from the composed read of the data pages. Every product —
ridden or scored — carries parents, producer and inherited region tags;
drafts are tagged `lang`, world objects `world`, and `material#85` both.

## Why the winner won

Two Reply candidates competed:

| candidate | producer | credit | request overlap | recency | total |
|---|---|---|---|---|---|
| `reply#86` (halley quote) | `quote_reply` | 2.0 | 0.1667 | 0.0769 | **2.5974** |
| markov drift reply | `finish_draft` | 0.1 | 0.1667 | 0.5 | 0.4867 |

Training credit — earned when calibration journeys through the taught
exchanges and rehearsal journeys through the document world succeeded —
plus request overlap selected the grounded quote, even against a more
recent drifting candidate. The winner's ancestry is fully recorded:
`reply#86 ← material#85 ← {document#84 ← fileref#9 ← region#8 ← region#5 ←
world#1, tokens#3 ← prompt#2}`.

Nothing in this journey was a stored route. Move `comets.txt` to a different
directory under a different name and the same evidence — term agreement,
locality inheritance, credit — finds it again (that is
[test_transfer.py](../tests/test_transfer.py)).
