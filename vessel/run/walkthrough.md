# One prompt, one journey

Prompt: `how often does halley return`, asked of a machine trained on
`samples/` with the sample world as its only root. Raw data: 
[trace.json](trace.json) (regenerate with
`python3 -m vessel chat "how often does halley return" --trace vessel/run/trace.json`).

Reply: **"Halley's comet returns about every seventy six years."**

Counters: 33 calls, 544 candidate considerations (widest single horizon: 10),
12 rejections, 23 products, 21 rounds.

## Initial neighborhood

The conversation heap opens with three entities: `model#0` (learned
transitions, affinities, credit), `world#1` (the permitted root), and
`prompt#2`. The first round's agenda, ordered by promise:

| capability | promise | why |
|---|---|---|
| `tokenize` | 6.735 | one hop from material/draft routes, prompt right here |
| `gates` | 4.475 | opens the world, but three hops of terrain from a Reply |

## Roads considered, in order

1. `tokenize(prompt#2)` → `tokens#3`.
2. `recall(tokens#3, model#0)` → `material#4` — taught sentences pulled in by
   the weak word *does* (rosemary and garden lessons). A road that exists but
   points the wrong way.
3. `quote_reply(material#4, tokens#3)` → **rejected**: no lesson sentence
   faces *halley*; the capability returns None — "not applicable here".
4. `seed_draft` → `draft#5`, then ten alternating `extend_draft` /
   `finish_draft` rounds. The draft spirals longer through the learned
   transitions (each re-entry is a *new* draft entity, so this loop is heap
   evolution, not plumbing) until `finish_draft` produces `reply#15`:
   *"Rosemary and thyme grow in the garden is quiet today."* — fluent drift,
   wrong terrain.
5. The first Reply candidate starts the patience window rather than ending
   the search. `gates(world#1)` → `region#16` (the root region, tagged
   `world`).
6. `survey_region` reveals `garden`, `sea`, `sky` (`region#17–19`) — one
   neighborhood, nothing deeper materialized.
7. Two further surveys reveal `fileref#20` (`comets.txt`) and `fileref#21`
   (`tides.txt`).
8. `read_file(fileref#21)` → `document#22` (tides); `glean(document#22,
   tokens#3)` → **rejected** — no sentence faces the prompt.
9. `read_file(fileref#20)` → `document#23` (comets); `glean` → `material#24`:
   one sentence, *"Halley's comet returns about every seventy six years."*
   Its locality is inherited from both parents: `['lang', 'world']`.
10. `quote_reply(material#24, tokens#3)` → `reply#25`.

## Heap changes

23 products entered the medium: tokens, one lesson material, eleven drafts,
two replies, four regions, two filerefs, two documents, one world material.
Every product carries parents, producer and inherited region tags; drafts
are tagged `lang`, world objects `world`, and `material#24` both.

## Why the winner won

Two Reply candidates competed:

| candidate | producer | credit | request overlap | recency | total |
|---|---|---|---|---|---|
| `reply#25` (halley quote) | `quote_reply` | 1.9429 | 0.1667 | 0.5 | **2.6981** |
| `reply#15` (markov drift) | `finish_draft` | 0.175 | 0.1667 | 0.1 | 0.4167 |

Training credit (earned when calibration journeys through the taught
exchanges succeeded by quoting) plus recency selected the grounded quote.
The winner's ancestry is fully recorded: `reply#25 ← material#24 ←
{document#23 ← fileref#20 ← region#19 ← region#16 ← world#1, tokens#3 ←
prompt#2}`.

Nothing in this journey was a stored route. Move `comets.txt` to a different
directory under a different name and the same evidence — term agreement,
locality inheritance, credit — finds it again (that is
[test_transfer.py](../tests/test_transfer.py)).
