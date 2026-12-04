# One prompt, one journey

Prompt: `how often does halley return`, asked of a machine trained on
`samples/` with the sample world as its only root. Raw data: 
[trace.json](trace.json) (regenerate with
`python3 -m vessel chat "how often does halley return" --trace vessel/run/trace.json`).

Reply: **"Halley's comet returns about every seventy six years."**

Counters: 96 calls, 3848 candidate considerations (widest single horizon: 12),
49 rejections, 51 products, 49 rounds.

## Initial neighborhood

The conversation heap opens with three entities: `model#0` (learned
transitions, affinities, credit), `world#1` (the permitted root), and
`prompt#2`. No capabilities are declared anywhere: the composer reads them
off the modules that define what sits on the heap and what is sought. The
first round's agenda, ordered by promise:

| capability | promise | why |
|---|---|---|
| `tokenize` | 8.579 | one hop from material/draft routes, prompt right here, credited |
| `gates` | 5.915 | opens the world; rehearsal during training taught that this ground is promising |

## Roads considered, in order

1. `tokenize(prompt#2)` → `tokens#3`.
2. `recall(tokens#3, model#0)` → `material#4` — taught sentences pulled in by
   the weak word *does* (rosemary and garden lessons). A road that exists but
   points the wrong way.
3. `quote_reply(material#4, tokens#3)` → **rejected**: no lesson sentence
   faces *halley*; the capability returns None — "not applicable here".
4. `seed_draft` → `draft#5`, then ten consecutive `extend_draft` re-entries
   (the learned `extend_draft:draft<extend_draft` affinity keeps the chain
   tight) before `finish_draft` produces `reply#15`:
   *"Rosemary and thyme grow in the garden is quiet today."* — fluent drift,
   wrong terrain. Each re-entry consumed a *new* draft entity, so this loop
   is heap evolution, not plumbing.
5. The first Reply candidate starts the patience window rather than ending
   the search. `gates(world#1)` → `region#16` (the root region, tagged
   `world`).
6. `survey_region` reveals `garden`, `sea`, `sky` (`region#17–19`) — one
   neighborhood, nothing deeper materialized.
7. Two further surveys reveal `fileref#20` (`comets.txt`) and the other
   habitats' files.
8. `read_file` and `glean` work the nearby files; tides faces away (its
   glean is rejected — no sentence overlaps the prompt).
9. `read_file(fileref#20)` → `document#29` (comets); `glean` → `material#30`:
   one sentence, *"Halley's comet returns about every seventy six years."*
   Its locality is inherited from both parents: `['lang', 'world']`.
10. `quote_reply(material#30, tokens#3)` → `reply#31`.
11. During the remaining patience window the journey keeps wandering: it
    opens `beds.json` and begins a composed parse (a trail of `parse`
    states) that never has to finish — lingering exploration is bounded,
    and the selection below does not wait for it.

## Heap changes

51 products entered the medium: tokens, lesson material, drafts, two
replies, regions, filerefs, documents, world material, and a tail of parse
states from the wandering read of `beds.json`. Every product carries
parents, producer and inherited region tags; drafts are tagged `lang`,
world objects `world`, and `material#30` both.

## Why the winner won

Two Reply candidates competed:

| candidate | producer | credit | request overlap | recency | total |
|---|---|---|---|---|---|
| `reply#31` (halley quote) | `quote_reply` | 2.0 | 0.1667 | 0.0417 | **2.5833** |
| `reply#15` (markov drift) | `finish_draft` | 0.275 | 0.1667 | 0.0278 | 0.5078 |

Training credit — earned when calibration journeys through the taught
exchanges and rehearsal journeys through the document world succeeded —
plus request overlap selected the grounded quote. The winner's ancestry is
fully recorded: `reply#31 ← material#30 ← {document#29 ← fileref#20 ←
region#19 ← region#16 ← world#1, tokens#3 ← prompt#2}`.

Nothing in this journey was a stored route. Move `comets.txt` to a different
directory under a different name and the same evidence — term agreement,
locality inheritance, credit — finds it again (that is
[test_transfer.py](../tests/test_transfer.py)).
