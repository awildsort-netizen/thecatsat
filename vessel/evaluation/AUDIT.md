# Architecture audit

The implementation provides a learned system inside an authored hypothesis
space. The existence of a heap, several routes or repeated function application
does not by itself show that coherent conversation has emerged.

| Component | Authored mechanism or choice | Learned from permitted files |
| --- | --- | --- |
| Heap | Scope/handle identity, versioning, deferred typed collection/field projection, invalidation, pure-function contract | Available objects and intermediate states depend on the supplied situation; heap semantics are not learned |
| Composer | Module discovery, type/name/causal/definition/recency indexes, bounded situated horizon, binding bonuses, primitive-default threshold, beam/depth/call limits, structural stall detection | Example replay supplies global function credit, averaged over teaching examples; candidate evidence contributes to contextual proximity |
| Model construction | A request for `Model` from discovered learning capabilities, typed `Lessons`/`Syntax`/`Tokens`/`Statistics`/`Preferences` intermediates, assembly definition | Contents of those heap objects come from the current corpus; the chosen learning algorithms are authored |
| Capabilities | Whole-document quotation, optional same-type split/chunk expansion, combination, token extension, induced realization, file/object observations | Corpus content, generated continuations, learned-rule outputs and observed data vary with training; no global passage selector |
| Conditional language | Tokenization/possessive base features, role-separated binary unigram/bigram and prefix features, balanced vocabulary tree, hierarchical-softmax objective, smoothed copy mixture and optimizer | Output vocabulary, feature/decision weights and source-word copy rate estimated from teaching data |
| Candidate ranking | Context/candidate lexical interactions, binding/source measurements, contextual unit classifier and relative aggregation, comparison construction | Unit-classifier and pairwise coefficients; source renaming/displacement/expanded-observation comparisons have provenance; no unconditional output-word prior |
| Sequence induction | Pairwise alignment, bounded contiguous slots, history boundaries, copy/lower/upper/capitalize/title hypothesis set, support/ambiguity checks | Input anchors, linked variables, output literals/templates and supported operations |
| Corpus | Root and extension restrictions for explicit training, byte/file limits, common sensitive-name exclusions | Readable source material and authored conversation demonstrations |
| Live world | Root validation, neutral enumeration, bounded metadata-page recurrence, separate file read, safety policy and provenance trails | Composer proximity uses Compass affinities shaped by teaching examples; no positive-name gate or precomputed filesystem map |
| Text recognition | Byte-prefix features, permitted decoding alternatives, classifier optimizer and strict full-decoding checks | Text/binary coefficients fitted from explicit labelled byte examples; live filenames do not determine text status |
| Reconstruction curriculum | Bounded gap/deletion/reorder operations and selection budget | Exercises drawn from supplied plain documents, with source-span provenance |
| Binding comparisons | Remove/replace support for an executable taught claim, learned-rule constraint measurements, comparison budget | Rank coefficients distinguishing supported and unsupported situations; every comparison retains original pair IDs and no replacement answer is supplied |
| Episode memory | Bounded two-turn candidates, executable induced-rule outcome oracle, retention/recall features and generated delay/correction operations | Retention and recall coefficients, preferences between competing contexts; generated situations retain source-pair IDs |
| JSON experiment | Supplied grammar atoms, frame/cursor representation, syntax guards, resource bounds and file-to-state bridge | Example replay selects between compatible int/float interpretations; JSON syntax is not learned |
| Learned format reader | Native types, affix/join family, recursive collection operations, alignment and ambiguity/resource bounds | Delimiters, separators, literal spellings and supports from 16 shallow examples; Model.grammar enters ordinary chat through the heap |

The ranker uses teaching-derived evidence and context/candidate lexical
interactions. A response can win through a retrieval-like route even when the
token model and rule inducer are present. Some correctly selected responses may be exact copies
of teaching replies. Those cases are legitimate observations, but do not prove
generative transfer. A learned template applied to new bound values is stronger
evidence of structural transfer; it still says little about broad semantic
understanding. The available copy and case operations are supplied by code,
while the learner must determine when the examples support one.

The copy-mixture mechanism is authored; its rate is a Jeffreys-smoothed estimate
from teaching output words also present in the corresponding input/history. It can
assign probability to an unseen source word and reduces a systematic penalty
against novel bindings while keeping end-of-sequence prediction reachable.
This is a copying prior, not semantic understanding. The token
model and rules are jointly trained on the teaching set; a rule supported by
at least two consistent examples remains evidence when fitting candidate scores
on those examples. This is training evidence, not a held-out evaluation, and
must not be described as leave-one-out rule induction.

Model fitting now uses the same composer to discover learning capabilities over
typed heap objects. Each capability requests its inputs rather than invoking the
other capabilities; assembly becomes possible when the required learned objects
exist. This removes an explicit learner-call chain. It does not mean the system
learned which family of language model, optimizer or induction algorithm to use.

The raw conversation ledger is distinct from learned active-context selection.
The policy examines a bounded set of two-turn windows and selects a supported
episode; the raw ledger also supplies repetition evidence. Selected history
enters the conditional model as separate prior-user/prior-assistant features and
induced source patterns with explicit boundaries. This does not provide
unrestricted dialogue memory or reasoning over arbitrary history. Scoring defines directional, role-dependent interaction proximity;
bounded indexes retrieve an initial horizon near the current position before
contextual scoring. Products inherit input evidence and move that position.
The indexes, horizon policy and inheritance formula are authored. Some score
components are learned; no physical grid or fully learned geometry is claimed.

Live filesystem exploration is lazy. A configured `World` initially checks root
metadata; only an interaction with a directory lists its bounded metadata page,
and only a selected `FileRegion` is read into a `DocumentView`. A current `Compass`
combines filename/query overlap and learned word affinities, with a fixed depth
cost. Neutral regions remain explorable; finite pages and local horizons can
defer other regions. Reading newly available words supplies a verified source-copy
likelihood channel, not an automatic weight update or proof of factual truth.

Explicit training still eagerly reads a bounded permitted corpus. Its stored
text remains available as document objects that can be quoted or expanded.
The code therefore does not claim that every training step, token structure or
association is lazily discovered. It avoids a complete live-filesystem index;
it has not eliminated every materialized teaching structure. A compass shaped
by earlier examples is not a persistent map of prior files or answers.

The earlier supplied JSON experiment requests a structured result from a file region,
using ordinary discovered file, bridge and grammar capabilities. Its successful
re-entry and unseen nested structures demonstrate composition of supplied
operations. They do not demonstrate discovery of a JSON grammar or a generally
learned file-format decoder. Model persistence still uses Python's JSON library.

The separate learned-format reader is now part of ordinary chat composition.
Supervised source/native rows are distinct from conversation and language input.
Their learned Grammar is a Model field; compatible file-to-state, generic reader
and object-expansion capabilities can supply a selected native field response.
The 7 visible API/CLI integration tests check winner ancestry, live file changes,
renaming/nesting, metadata pages and responsiveness. They are development evidence,
not a substitute for the independently held conversational confirmation.

Typed lookup/index generations and scoped score caches avoid repeatedly checking
unchanged context. Numerical Evidence can be reused within a heap when model
revision, prompt/history/ledger, text and material match; typed context reads still
occur on hits. Invalidation/isolation tests cover these keys. Missing typed scorer
context can activate compatible authored producers. A new context or prompt can
reshape prior interactions. In-memory pure
functions and scorers remain a required contract; filesystem observations are
explicit and bounded within a fresh per-turn world. This dependency bookkeeping
is authored execution machinery, not evidence of learned intelligence.

The expanded teaching corpus is authored data and deliberately contains repeated
structures. There is no hand-written greeting/acknowledgment dispatch table, but
training data can still bias or overfit behavior. A conditional token model can
memorize, emit nonsense, or reproduce corpus fragments. An induced rule may
generalize the wrong relation or refuse a reasonable paraphrase. Candidate
ranking is not a calibrated correctness probability, and uncertainty examples
do not create a general ability to recognize unknown facts.

Required behavioral evidence therefore includes raw unseen conversations,
copy/novelty accounting, changed teaching with fixed evaluation inputs, removed
or shuffled pairing controls, and traces showing which learned evidence favored
the selected composition. Unit tests and development scores are separate from
that evidence. No final behavioral result is asserted in this audit.
