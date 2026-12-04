# Vessel

An experimental vessel machine: a conversational program whose behavior is
learned from files and produced by situated composition. Python 3.10+,
standard library only. No external model or service answers anything.

The vessel is not a shell around computation; it is the medium computation
moves through. A reply is a trajectory through a shaped space of available
objects and small functions, not the execution of a prewritten path.

## Run

From the repository root:

```sh
python3 -m vessel train                 # learn from vessel/samples
python3 -m vessel chat                  # interactive; /why explains, /quit leaves
python3 -m vessel chat "what are neap tides?" --trace
python3 -m vessel chat -r /path/to/permitted/material "your question"
python3 -m unittest discover -s vessel/tests -t .
```

`train` writes a JSON snapshot (default `.vessel/machine.json`); `chat` reads
it. `-r/--root` grants read access to a directory; the default root is the
sample world. `--trace` prints a journey summary to stderr, or writes full
JSON when given a file path.

## The composer

[compose.py](compose.py) discovers ordinary annotated functions from modules
— no registration, no factories, no central dispatcher. To fill a parameter
it weighs evidence: type compatibility, parameter/role name agreement, the
function body's own vocabulary, conversational focus, shared locality tags,
provenance, recency, and learned credit. Score components are retained so a
trace can say why something was near ([score.py](score.py)).

Adding a `greeting: str` parameter to a function is enough to receive a
suitable value from the heap or a module constant; no call sites change,
because the composer is the only call site. Compatible implementations are
alternatives weighed by the same evidence; training credit steers the choice.
An `X | None` parameter binds absence through ordinary scoring — a present
compatible value simply outweighs it.

## The heap

A [Heap](heap.py) is one conversation's situation: entities with identity,
provenance (producer and parents), locality tags, and recency. Products
inherit locality from their inputs and maker. `update` supersedes an entity
while keeping lineage; retired things leave the live scene but stay visible
to ancestry. Separate conversations are separate heaps; nothing is global.
Values are treated as immutable — evolution happens by deriving new entities,
never by mutating old ones in place.

What has been provided is tantamount to what can happen: the same functions
over different heaps produce different valid behavior, and adding one object
can make a new composition available with no dispatcher to edit.

## Scoring is the geometry

`proximity(entity, parameter, annotation, capability, context)` is contextual,
directional and asymmetric — the same object can be near one parameter of a
function and distant from another. Per parameter, only a bounded local
horizon of candidates is ever scored (`Budget.horizon`); locality is the
defense against exhaustive search. Some signals are stable terrain (types,
definition locality), others are weather (focus terms from recently arrived
entities, recency, credit).

## Exploration and iteration

The composer runs rounds against the current heap. Each round it gathers
locally bindable interactions, orders them by promise (terrain distance to
the goal type plus credit plus binding quality), applies the best unattempted
one, and lets the product re-enter the medium. A capability returning `None`
means "not applicable here"; a product the live heap already contains is no
new information.

Loops are heap evolution: `extend_draft(draft, model) -> Draft | None`
re-fires as each longer draft arrives, with no written loop. Repetition that
produces nothing new is `Stalled`; spent budgets are `Exhausted`; an empty
local frontier is `Missing`. When a first acceptable goal appears the
composer lingers a few bounded rounds (`Budget.patience`, reset by each new
candidate) so several compositions compete, then selects by producer credit,
request overlap and recency — the trace records why the winner won.

## The open world

[world.py](world.py) treats the filesystem as lazy terrain: configured roots
are gates, directories are regions revealed one neighborhood at a time, files
become documents whose prompt-facing sentences become material. Nothing is
indexed in advance; adding a file changes later answers through rediscovery
alone. Reads are bounded (64 KiB, depth 6, 24 entries per region) and gated:
hidden, sensitive-named, oversized, binary, symlinked, or out-of-root things
are quietly elsewhere.

## Training

[learn.py](learn.py) reads `*.jsonl` conversations (`{"user": …,
"assistant": …}`) and `*.txt` documents. It learns transition counts,
prompt→response token affinities, and — by re-living every taught exchange
through the composer — navigation credit for the capabilities that carried
successful journeys. Routes are never stored; credit and affinity transfer to
rearranged worlds where replaying a path would fail (see
[test_transfer.py](tests/test_transfer.py)). Tests assert destinations, not
exact traces.

## Walkthrough

[run/walkthrough.md](run/walkthrough.md) narrates one real traced prompt:
initial neighborhood, regions discovered, roads considered, heap changes,
the two competing replies, and the selection. The raw journey is
[run/trace.json](run/trace.json).

## Current limitations

- Language quality is deliberately simple (quoting and bigram drift); the
  architecture, not fluency, is the demonstration.
- The composer does not construct fresh dataclass instances field-by-field;
  values come from the heap, constants, or provider capabilities.
- Calibration credits capability names; binding-level affinities
  (`cap:param=role`) are scored but not yet trained.
- Region-level navigation credit is not learned; world steering relies on
  term evidence, so poorly named material can stay beyond the horizon.
- One winner is chosen per turn; there is no multi-turn planning memory
  beyond what persists on the conversation heap.

Most valuable next extension: train binding-level and region-level
affinities from calibration journeys run inside training worlds, so learned
navigation deepens beyond capability credit while remaining route-free.
