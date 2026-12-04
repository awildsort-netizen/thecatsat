# Development record

The original six-pair prototype was unproven as a conversational system. Its
mechanical tests passed while an ordinary greeting and acknowledgment produced
the same unrelated sentence. The old production source/model and the original
algorithm trained on the expanded teaching corpus are preserved separately.

The teaching corpus is `samples/`. `development.json` is deliberately visible
during implementation. Its repeated-topic examples have new values; two recall
questions reuse a taught current-user string with different histories. They are
development checks, not held-out results. The reported user greeting and
acknowledgment, and ad hoc `bookbinding`/`crystal windmill` probes, are also
development material and must not be counted as fresh final evidence.

Recorded development iterations (all 14 turns; unchanged narrow checks):

| Result file | Passed turns | Important interpretation |
| --- | ---: | --- |
| `development-result.json` | 4 | Copied neighboring examples displaced correct new bindings. |
| `development-result-2.json` | 11 | Stronger negatives and exact induced evidence helped; copied topics and partial replies remained. |
| `development-result-3.json` | 11 | Excluding the target from nearest-pair evidence removed a training shortcut, but did not solve coherence. |
| `development-result-4.json` | 13 | Copy-aware probabilities allowed novel details and recall; greeting check admitted an inadequate answering question. |
| `development-result-5.json` | 12 | Echo/truncation negatives exposed further ranking limitations; regression retained rather than hidden. |
| `development-result-6.json` | 13 | Binary context evidence improved learned conditioning; overlapping source units could repeat sentences. |
| `development-result-7.json` | 13 | Context-feature dropout and deduplication preserved novel bindings; the farewell paraphrase still failed. |

These figures do **not** prove successful conversation. The raw replies remain
in every artifact. Earlier greeting and spliced factual replies sometimes passed
regex checks while being partial or awkward. Final evidence therefore requires
independent manual review as well as the narrow checks.

The first independently frozen conversations and controls were run and failed;
their cases are now exposed diagnostics (`FINAL_REVIEW.md`). A second frozen
confirmation remains withheld from implementation and unrun against a new
candidate. Each set must be run against frozen source/model, with failures
retained. No source/data revision after exposure can be described as a fresh
evaluation of the same cases.

Evidence must distinguish three claims: changed conditional token predictions,
successful selected responses with unseen variable bindings, and coherent
multi-turn conversation. A copied greeting can support the third claim but
cannot establish generative transfer. Marker remapping alone is also insufficient:
the old retrieval/association prototype could already do that. Novel linked-slot
outputs, changed teaching outcomes, conditioning-removed controls, source-copy
measurements and causal heap traces are the stronger checks.

The architecture also has independent criteria: demand-driven model construction,
bounded contextual neighborhoods, inherited proximity, scoped identity/updates,
productive re-entry, and stalled/non-exhaustive search reporting. Passing those
tests is necessary evidence of the mechanism, not a substitute for the behavioral
evidence above.

## Current contextual-memory candidate

The full CLI-trained `.vessel/confirmation-candidate.json` uses 61 authored pairs,
24 source reconstruction exercises, 85 memory situations and 18 rank support
counterfactuals. Teaching data is unchanged. Its recorded development result in
`development-round2-current.json` passes 13/14 narrow checks, with zero errors or
repeated replies. These repeatedly inspected development cases are not fresh
confirmation. Two follow-up inputs occur in teaching/memory/comparison records;
12 current inputs have no exact effective-training overlap. Six replies are
whole contiguous corpus copies, so this score is not proof of general generation.

The remaining farewell appends a rosemary sentence to an appropriate goodbye.
Separately exposed missing-history probes suppress the old unsupported personal
claims but can produce irrelevant chatter. Negative-only counterfactual claim
calibration does not identify a useful alternative reply. The hidden second
confirmation has not been run against this candidate.
