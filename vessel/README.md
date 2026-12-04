# Vessel

A local experiment in learning and composition. Python 3.10+, standard library
only; no external language model, service or model download. This implementation
is independent of the repository's older composers.

## Run

From the repository root:

```sh
python3 -m vessel train vessel/samples
python3 -m vessel chat
python3 -m vessel chat --root /path/to/permitted/material
python3 -m vessel chat 'What soil does rosemary prefer?' --trace
python3 -m unittest discover -s vessel/tests -v
```

`/why` shows the previous reply's sources, route, memory selection and learned
score evidence; `/quit` exits. `t` and `c` alias `train` and `chat`. `-m PATH`
selects a snapshot (default `.vessel/model.json`). Repeated `-r/--root DIR` options
replace live read roots for that session without retraining or changing the
snapshot. Restart a running Python chat to load changed code or a new model.
Optional zsh completion is in `_vessel`.

## Composition, rather than a request dispatcher

A function declares its inputs and result. `Composer(module, ...)` discovers
annotated functions, public scalar constants and dataclasses. Existing heap
objects, fields and compatible computations can satisfy parameters. A string,
number or object parameter can be added locally without a dependency registry.
Dataclasses can be constructed when no computational provider supplies them;
existing instances are reused. Computational providers can return collections.

Declared list/tuple members and dataclass fields are local affordances. They
remain deferred until a concrete type is requested, then a bounded page enters
the heap with its identity, source and parent links. Thus a directory-to-directory
collection function can feed further directory interactions without a navigation
controller. A page of metadata is an observation, not a complete filesystem map.
`Any` and `object` do not open every deferred structure.

The ordinary chat uses this same mechanism. File objects can afford readable
`Document` objects. A document can be quoted whole, split into smaller documents,
chunked, parsed by a learned grammar, or combined with other text. Smaller text
keeps its source and span. These are alternative compatible functions; there is
no global sentence sorter, preselected passage stage or JSON intent branch.
Decoded object regions can expose child regions through the same collection
mechanism and supply response data. An unreadable or incompatible object does
not make those capabilities succeed.

Names, definition locality, shallow AST body evidence, type compatibility,
causality, learned route credit and discovered `(Fit) -> Evidence` functions guide
bindings. Scores describe a candidate's fit to a particular parameter/function/
context. An indexed local horizon is retrieved before scoring. Products inherit
locality and move heap focus; changing the medium changes reachable interactions.
Missing typed scorer context can activate compatible authored producers.

`Example(target, inputs, expected)` teaches function credit through executable
outcomes. Function preferences and candidate scores influence exploration, but
the search remains bounded and incomplete. It does not enumerate every program
or guarantee a global optimum. Traces preserve the considered neighborhoods,
projections, context reads, scores, heap changes, rejected calls and selected
ancestry. Source claims should be checked in the winner's ancestry, not merely
against objects elsewhere on the heap.

## Scope and iteration

Each `Heap` is a scope. `add` creates a slot, `provide` binds inputs, and `reuse`
preserves identity. `update` keeps a logical handle, increments its revision and
invalidates descendants. Arbitrary in-place mutation is outside the contract.
Input aliases and distinct equal objects are not silently merged.

Functions can consume evolving state and return new state of the same type.
The composer can re-enter them as new local objects become available. Useful
iteration, fixed points, oscillation and changed-context spirals are tested.
A repeated unchanged interaction is memoized; a genuinely stalled branch is
reported without rejecting productive cycles. `Missing`, `Ambiguous`, `Stalled`
and `Exhausted` distinguish unavailable inputs, unresolved alternatives, lack of
progress and resource limits.

Interactive chat retains a heap and updates `Request(text, ledger)` each turn.
The learned memory policy supplies a situated `Prompt`; low-level clients should
seed the request when they want that policy applied. Separate conversations use
separate heaps. Typed scorer lookup requires an unambiguous scope; it is not a
fully general selector among several deliberately live conversation contexts.

## What training learns

Training itself requests `Model` through discovered learning capabilities over a
`Corpus`. Typed intermediate objects request their dependencies; the entry point
does not call learners in a fixed order. Algorithms and hypothesis families are
authored; their fitted contents come from examples.

Conversation JSONL rows contain `user`, `assistant` and optional alternating
`history`. The supplied corpus has 61 authored conversation rows. It trains:

- A conditional hierarchical-softmax token model, including a learned source-copy
  mixture. Greedy and seeded sampled continuations grow through composer re-entry.
- Pairwise response preferences and contextual sentence compatibility. Features
  relate input/history words, output words, supported bindings, actually observed
  material, repetition and language evidence. There is no unconditional output-word
  prior. Generic source substitutions and expanded observations teach grounding
  and selection; their provenance is stored separately from authored dialogue.
- Conservative linked-span rules from at least two consistent demonstrations.
  Novel values can fill learned slots. Available copy/case operations are supplied;
  arbitrary semantic paraphrase understanding is not established.
- Retention and recall preferences from executable teaching outcomes, including
  delayed and displaced contexts. Selected active history differs from the raw
  audit ledger. This is bounded episode retention, not unrestricted memory.

Plain documents also produce bounded gap/deletion/reordering exercises.
Authored rows, generated exercises, memory situations and comparison provenance
are counted separately. Reading a file during chat does not silently train weights.

## Learned file formats in ordinary chat

Supervised format rows contain `source` and a native target `value`, separately
from conversation rows. Sixteen shallow examples in `samples/format.jsonl` teach
string/integer affixes, container delimiters, separators and true/false/null
spellings. They do not enter the language corpus as dialogue. A typed learning
capability supplies `Model.grammar`; snapshot version 4 stores its rules and
support provenance. Older snapshots remain loadable, but must be retrained with
format lessons to supply this capability.

Generic cursor, string, literal and collection operations in `formatflow.py`
apply the learned conventions. The ordinary chat composer discovers these
operations, file observations, the file-to-state capability and decoded-object
expansions. A new JSON-shaped file can supply a selected native field value
through this same chat entry point. No JSON parser library reads that live input.
The trusted teaching container and snapshot storage still use Python's JSON
library; these are distinct from the learned live reader.

The native type family and recursive delimited-collection operations are
supplied. This is restricted format-convention induction, not arbitrary grammar
or algorithm discovery. The current learned subset supports safe unescaped
strings, canonical signed decimal integers, lists/maps and primitive literals.
Escapes, floats, flexible whitespace and ambiguous encodings are unsupported.
Ordinary chat also has finite shared search resources. Tests change all literal
conventions, remove separator evidence, shuffle pairings and check unseen nesting.
An independently chosen third format is recorded in
[the format experiment](run/format-learning.md). The earlier supplied full JSON
automaton in `jsonlang.py` is a separate comparison, not the learned chat reader.

## Files, resources and responsiveness

Live roots are read-only, with anchored no-follow opens, sensitive-name and
hidden-file exclusions, strict decoding and finite limits. A learned byte-prefix
classifier supplies text/encoding evidence; live file extensions are unrestricted.
Only observed file contents enter that route. Directory functions enumerate
objects; contextual proximity favors useful interactions without blocking neutral
regions. Explicit metadata-page objects allow later pages to become available.

Default world limits are 64 entries per metadata page, four pages per directory,
depth eight and 256 KiB per file. A search horizon/type projection quota can defer
further objects. Chat uses a two-candidate beam, 16-object horizons, 4096 call
attempts, depth 512 and an eight-second failsafe checked between interactions.
These bounds express incomplete exploration, not guaranteed access to every file.
Pure capabilities must terminate; a between-interaction guard cannot interrupt
an arbitrary hanging Python call.

Explicit corpus acquisition remains eager and extension-restricted: by default
256 files, 256 KiB each and 4 MiB total. Stored teaching material is retained;
live discovery does not construct a global file index. Project-specific sensitive
names require explicit training exclusions or narrower live read roots.

Context generations and scoped score caches avoid repeatedly rescoring unchanged
situations. Cache tests compare values/scores and verify prompt, material, model
revision and scope invalidation. Performance tests exercise ordinary chat with
permitted files; loading/training time is separate from measured turn latency.

## Evidence and remaining work

[Integration tests](tests/test_integration.py) use ordinary API/CLI calls: new
files, renamed neutral paths, later metadata pages, changed contents in a retained
conversation, native parsed-value ancestry and bounded short-turn work. They are
visible development tests. [The protocol](evaluation/PROTOCOL.md) separates them
from independently frozen conversations, manual review, copy measurements and
counterfactual/ablation controls. The first frozen conversational result failed;
its cases are now exposed diagnostics, not fresh evaluation.

Generated or selected replies can still be irrelevant. Quoting and learned
anchored templates remain routes, and a passing copied reply does not establish
general generation. Uncertainty transfer is limited outside taught frames.
The original conversational goal remains open until independent unseen behavior
supports it. Broader semantic paraphrase and grounded uncertainty should be
pursued through outcome tests, rather than another request dispatcher.
