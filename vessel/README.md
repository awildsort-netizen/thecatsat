# Vessel

An experimental vessel machine: a conversational program whose behavior is
learned from files and produced by situated composition. Python 3.14+,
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
it. `-r/--root` grants read access to a directory and replaces the default;
with no `-r`, chat may read the vessel package itself, including `samples/`.
`--trace` prints a journey summary to stderr, or writes full JSON when given
a file path.

## The composer

[compose.py](compose.py) discovers ordinary annotated functions — no
registration, no factories, no central dispatcher, and by default not even a
module list: capabilities come from wherever the heap's current objects and
the requested type are defined. Definition locality is the wiring. When a
product from a new module enters the medium, the neighborhood widens and
the terrain is resurveyed — building an object can open routes that were
previously out of reach.

To fill a parameter the composer weighs evidence. Each signal is an ordinary
function that turns the tokens of a prospective binding into a number:
type, name, body, focus, region, kin, recency, and credit — including
provenance affinities such as `quote_reply:material<glean` ("this parameter
has gone well with values made by that capability"). Any public function
with that supply signature, in a module the heap has reached, joins the
score without registration. Its name is kept as a component, so a trace can
say why something was near ([score.py](score.py)).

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

Candidate selection normally uses the newest type-compatible entities. To
experiment with region-aware selection, pass `Budget(locality=True)` to
`compose` or `Machine.respond`: the bounded horizon mixes recent candidates
with candidates from the current focus regions before applying the same
proximity scoring. This can change the selected interaction. Region
neighborhoods are indexed as entities are added; retired entities are
excluded. The prototype still considers only the newest candidates within
each focused region, and goal selection retains its usual recency bound.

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
If no goal is found and the current frontier is exhausted, the composer
tries another bounded candidate window (`Budget.horizons`, default 2);
new products return it to the most recent window. Widening remains subject
to the call budget and appears in the trace.

## The open world

[world.py](world.py) treats the filesystem as lazy terrain: configured roots
are gates, directories are regions revealed one neighborhood at a time, files
become documents whose prompt-facing sentences become material. Nothing is
indexed in advance; adding a file changes later answers through rediscovery
alone. Reads are bounded (64 KiB, depth 6, 24 entries per region) and gated:
hidden, sensitive-named, oversized, binary, symlinked, or out-of-root things
are quietly elsewhere.

For Python-shaped source, `glean` uses syntax and token cues rather than a
filename whitelist to extract prompt-facing comments and docstrings. It
does not execute the source or quote code and ordinary string literals as
comments. Unparseable source may instead be treated as ordinary text.
The default chat root is the vessel package, so source and documents there
are already in reach. Pass `-r` to look somewhere else instead. A document
opened during chat carries the prompt's words. Prose, comments, and
docstrings update a successor of the model (`absorb`); that successor is
the live model for the rest of the conversation, and the trained snapshot
is left unchanged. Data files are entered only when those words face the
text. If the search ends with no facing reply, the gathered language of
the files actually opened is what speaks.

## Training

[learn.py](learn.py) reads `*.jsonl` conversations (`{"user": …,
"assistant": …}`) and `*.txt` documents. It learns transition counts,
prompt→response token affinities, and — by re-living every taught exchange
through the composer and rehearsing document lookups through the world —
navigation credit: for capabilities, for parameter↔role bindings, and for
the provenance of bound values. JSON pages are rehearsed too, which is how
the step order of the composed reader below is learned. Routes are never
stored; credit and affinity transfer to rearranged worlds where replaying a
path would fail (see [test_transfer.py](tests/test_transfer.py)). Tests
assert destinations, not exact traces.

A test marked `@train` is a lesson the composer can read. `train` reads
those files. Each marked string assertion is cut where the test's own
variables sit: an assigned value found inside the assertion, or a hole in
an f-string, becomes `{name}` in a template. `fill` writes one heap ink
into the hole of the same name, and the composer re-enters it until the
template can be spoken. The assertion is the specimen. Later ink can fill
the same template; see [test_template.py](tests/test_template.py).
A value claimed by two names stays as `{left|right}` until an ink chooses.
Seeing the same lesson again does not raise credit a second time.

[fixed.py](fixed.py) reabsorbs only `@train` source, renders one held-out
ink through `render`, and records whether those observations are stable,
improving, drifting, oscillating, or blocked. The report is
[run/fixedpoint.md](run/fixedpoint.md).

## Reading JSON through the medium

[json/read.py](json/read.py) is not a parser object. A `Parse` state lives on
the heap and tiny capabilities — `take_key`, `take_string`, `take_number`,
`take_word`, `open_/close_` containers, `finish_json` — each apply only
when the text ahead is their kind of ground, returning the next state. The
parse loop, including nesting, emerges from composer re-entry; malformed
text simply leaves no applicable interaction. The first `Parse` product
widens the discovered neighborhood to the reader's module mid-journey.

`start_json` in [world.py](world.py) gates on shape (`.json` or a leading
`{`/`[`), and `glean` declines the same ground: prose is read as sentences,
data as structure. Parsed leaves become quotable material through `peek`,
so dropping `config.json` into a permitted root lets ordinary chat answer
*"what port does the server use"* with *"Server port is 8080."* — no code
changes, no registration. Training rehearsal teaches the step-order
affinities (`open_object:state<take_key`, `peek:json<finish_json`, …) that
make these journeys efficient; the trusted stdlib parser is used only as a
teaching reference, never to answer.

## Walkthrough

[run/walkthrough.md](run/walkthrough.md) narrates one real traced prompt:
initial neighborhood, regions discovered, roads considered, heap changes,
the two competing replies, and the selection. The raw journey is
[run/trace.json](run/trace.json).

## Chunks, seams and gluing

[json/seam.py](json/seam.py) lets parsing begin wherever evidence exists. A
`Chunk` is a source interval cut anywhere — inside a string, an escape, a
number, a literal. `survey_chunk` reads it under every lexical-state
hypothesis its position allows ("outside any string", "inside a string",
"mid-escape"), producing a `Fragment` whose readings keep their edges
honestly partial: a raw lead that may continue an earlier token, certain
interior tokens, a raw tail that may continue in the next chunk. A `}` in
the middle of a chunk may be structure or string content; both readings
survive until source evidence decides, and scoring never overrides a
contradiction (a hypothesis dies when its text cannot be that ground).

This is sheaf-like without the category theory: fragments are local
sections, `abut` makes the boundary between adjacent fragments an explicit
`Seam` artifact, and `glue_seam` joins exactly the readings whose states
can meet across it — splicing strings, escapes, numbers and literals split
by the cut. A fragment with more closers than it can account for keeps the
values it built and exposes the unexplained closers as outward boundary
information; no parent is ever invented, and unknown stays distinct from
JSON null because the unknown is never represented as a value at all.

Chunk boundaries never change the complete value:
[test_jsonseam.py](tests/test_jsonseam.py) checks every single split
position, random multi-way chunkings, regrouped joins (associativity), and
that globally malformed input still fails under every chunking.

Gluing is demand-driven. `pluck` answers a `FieldAsk` from a lone fragment
when the field is locally complete — a consumer that needs one value does
not force a global join, and a mid-document fragment can answer honestly
(carrying its hypothesis) while the rest of the document never arrives.
Only a consumer requesting the complete root (`finish_fragment` → `Json`)
creates demand for full coverage, resolved edges, and strict validation.
Completeness is the consumer's requirement, not a prerequisite.

## Structural binding: the signature is the request

[json/bind.py](json/bind.py) closes the loop from JSON to ordinary code. A
caller defines a local dataclass and an ordinary function:

```python
@dataclass(frozen=True)
class CrewMember:
    name: str
    role: str

def describe_crew(members: list[CrewMember]) -> str: ...
```

With a suitable `.record`/`.json` document on the heap (or a file in the
world), `fulfill(describe_crew, heap)` satisfies the signature with no
loadCrew function, no adapter, no registration and no caller-written
parsing: the requested `Shape` becomes a heap artifact, the composer finds
the reading route, `match_shape` recognizes the structural correspondence,
and `project` fans the suitable objects onto the heap in document order.
Extra JSON fields (`score`) are ignored by a permitted projection; missing
required fields and wrong types make a candidate unsuitable with the reason
preserved; `int` may widen to `float` as a legitimate conversion; null
never stands in for unknown. Nested requested structures are built by the
same rules, and `match_fragment` binds from a lone fragment when its local
evidence suffices.

A singular request (`describe_person(person: CrewMember)`) with several
suitable objects is selected only when context justifies it (a hint with a
unique best overlap); otherwise it is honestly `Ambiguous`, never an
arbitrary pick.

## Writing as observation

[json/write.py](json/write.py) mirrors the reader. Reading constructs an
internal value from an external serialized observation; writing projects an
internal value into one. A `ToWrite` request affords an `Emit` state, and
small capabilities — `put_string`, `put_number`, `put_word`,
`open_/grow_/close_` for arrays and objects, `seal` — each apply only when
the top of the agenda is their kind of ground. No `json.dumps` hides behind
the route ([test_jsonwrite.py](tests/test_jsonwrite.py) bars stdlib JSON
inside composed operations and verifies with it only outside them). The
sealed `Observation` carries text, source value, validity and completeness;
provenance and route live in the trace. Ambiguous, partial, unknown,
unsupported and non-finite values leave no applicable interaction — the
writer refuses to manufacture valid-looking JSON.

Round trips are semantic, with type-sensitive equality: booleans are not
numbers, null is distinct from absence, array order matters, key order does
not, numeric spelling need not survive. `ToWrite(canonical=True)` pins key
order when byte-stable output is wanted.

## Self-persistence

[persist.py](persist.py) is the experimental composed path beside the
trusted default (`Model.save`/`Model.load` remain stdlib and remain the
default). `warm_cycle` serializes a real model's snapshot through the
composed writer, reads it back through the composed reader, compares with
semantic equality, and returns the rebuilt model ready to activate; writes
go through a scratch file and an atomic host-side replace, so the only real
snapshot is never at risk. The untrained experiment is preserved in
`cold_read`: a minimal seed reads the snapshot before the learned credit it
contains is active, the result is verified externally, and only then are
the reconstructed affinities introduced and shown navigating — the vessel
reads its own credentials before using them. A fully composed cold start
(bootstrapping with no trusted I/O at all) is deliberately not attempted
yet.

Distinctions worth keeping straight:

- **Route composition** — the composer discovering and executing small
  steps; never a monolithic parser or serializer behind a facade.
- **Example guidance** — examples and learned credit steer route selection,
  step order and numeric interpretation.
- **Syntax knowledge** — supplied by the small lexical/structural functions
  and validators; grammar is a hard constraint that examples cannot relax,
  and malformed input stays rejected.
- **Partial parsing** — fragments, seams and local sections; honest
  boundaries instead of premature commitment.
- **Self-reading** — the vessel's snapshot recovered through its own
  composed reader.
- **Self-writing** — the snapshot serialized through its own composed
  writer, stdlib barred from the route.
- **Warm persistence** — write-and-read with learned credit active
  (demonstrated, measured in [run/persistence.json](run/persistence.json)).
- **Cold self-hosting** — reading the credentials before using them
  (demonstrated from a minimal seed); a fully composed cold start remains
  future work.

## Performance: locality as structure, hot paths as carved code

GOAL.md's locality principle is implemented literally. The heap keeps
type-ordered neighborhoods, so a parameter's candidates come from
`Heap.recent(annotation, k)` — the local horizon — and the whole heap is
never scanned. Entity term sets and structural digests are computed once;
long texts digest without a full render.

Hot paths come from the workload. When agenda choices keep confirming what
the learned succession affinities predict (three in a row), the composer
takes a **groove**: [groove.py](groove.py) generates straight-line dispatch
source from `cap:param<producer` credit, and the chain runs without
per-step scoring — provenance, digests, budget and trace intact. The first
disagreement hands control back to scored exploration, so the groove is a
cache, never the intelligence; `train` writes the generated source beside
the model (`groove.py`) for inspection, and retraining recarves it.
Succession affinities fade with a candidate's age: "what comes next" is
about the frontier, not a permanent rank for stale products.

Two behaviors keep long journeys local. When a capability derives a single
product of the same type as exactly one of its parents, the parent is
superseded — the journey moved on, and the consumed `Parse`/`Emit` state
leaves the live scene instead of crowding every later horizon (lineage
stays visible; the old superlinear rescanning of accumulated parse states
came from exactly this crowd). And a round that still sifts fresh binding
combinations is exploration, not repetition: `Stalled` now requires rounds
in which nothing new was even attempted, so capabilities with many
near-equal bindings (seam joiners meeting several fragments) get sifted
rather than abandoned.

Measured on the machine's own 18 KB trained snapshot
([run/persistence.json](run/persistence.json)): the composed read took
16,643 interactions and ~35 s before this work; it now takes ~8.7 k calls
in ~4 s, and the full warm write-and-read cycle completes in ~12 s with the
final live heap at 3 entities. Writer rehearsal gives the write its own
grooves (~1.7 k ridden steps). Performance parity with stdlib JSON is not a
goal; the journey is the point.

## Current limitations

- Language quality is deliberately simple (quoting and bigram drift); the
  architecture, not fluency, is the demonstration.
- The composer does not construct fresh dataclass instances field-by-field;
  values come from the heap, constants, or provider capabilities.
- The JSON reader covers standard JSON without surrogate-pair `\u` escapes;
  duplicate keys keep the last value; long documents cost many interactions
  and can exceed a turn's budget.
- Seams glue adjacent fragments only; overlapping chunks are not yet
  reconciled as compatibility evidence.
- Projection fan-out deduplicates by value, so a JSON array with two
  identical objects projects a single instance of the requested structure.
- Warm self-persistence is experimental and slower than the trusted
  default, which remains in place; a fully composed cold start is not
  attempted.
- Region-identity credit is deliberately not stored (that would be a
  route); world steering relies on term evidence plus learned capability
  and provenance affinities, so poorly named material can stay beyond the
  horizon.
- One winner is chosen per turn; there is no multi-turn planning memory
  beyond what persists on the conversation heap.

Most valuable next extension: learned format induction — teach new
notations from supervised example rows (the way conversations and JSON
rehearsals already teach), so a reader for an unseen format can emerge from
lessons rather than authored step capabilities.
