Your goal is to create a fresh, working implementation of an experimental “vessel machine,” together with the clean composer and dependency-injection model needed to support it.

The repository may contain useful ideas, algorithms, or code fragments. Inspect it for inspiration, but treat it as reference material rather than the foundation. The existing code has drifted toward conventional coding practices; do not preserve its architecture merely for continuity. Start fresh, reusing isolated code only where it genuinely fits.

This is an unconventional architecture. Do not reduce it to a conventional chatbot, a retrieval pipeline, or a dependency-injection container with extra search features.

THE VESSEL

The vessel is not a shell around computation. It is the medium computation moves through.

Think cytoplasm rather than pipeline: available objects, small functions, contextual affinities, and local interactions produce behavior. A response is a trajectory through a shaped space of possible computations, not the execution of a prewritten path.

The aim is guided flow. Training and examples establish favorable conditions, but they should not prescribe every route. Adding functions, objects, files, and examples should enlarge or reshape the space of what can happen.

Leave room for character, surprise, and outputs that were not explicitly canned. Do not confuse clean implementation with sterilizing the possibility space. Prefer a clean composer with a fertile medium.

THE COMPOSER

The composer is responsible for discovering, wiring, and composing functions and objects that satisfy requested type signatures. It should require little or no registration boilerplate.

Use multiple sources of evidence when resolving dependencies:

- Type compatibility.
- Code and definition locality.
- Parameter, field, and variable names.
- Function bodies and how values are actually used.
- Provenance and previous interactions.
- Tests and executable examples that demonstrate successful compositions.
- Scoring functions that estimate contextual fit.

Adding a parameter or field should be enough to request a value, including primitive values such as strings and numbers, without requiring widespread call-site changes. Changing a function’s signature should normally remain a local change rather than triggering broad mechanical refactoring.

Alternative compatible implementations should be explorable without explicit factories or centralized registration. Polymorphism should emerge from composition and selection.

Tests should not merely verify code already written. Where practical, they should teach the composer what successful compositions and useful navigation decisions look like.

Names, locality, and function bodies are evidence, not infallible semantic rules. Avoid turning any one signal into a rigid special case.

THE OBJECT HEAP IS THE EXECUTION MEDIUM

The object heap is central. It is not merely a cache of constructed dependencies or a collection of singletons.

The heap represents the current situation in which computation occurs. It contains the values, objects, learned models, conversational state, intermediate results, discovered regions, and provenance presently available to the composer.

The composer may satisfy a parameter by:

- Reusing a suitable existing heap object.
- Constructing a fresh instance.
- Updating an existing object where appropriate.
- Producing a derived object while preserving the original.
- Composing other functions that can provide the value.

Do not assume execution must begin by constructing one static dependency graph that is then evaluated unchanged. The composer should be able to operate incrementally against the current heap. Each interaction can change what is available and which compositions become possible next.

The same functions operating on different heaps may therefore produce different behavior. What has been provided is tantamount to what can happen.

Be deliberate about object identity, mutation, lifetime, and scope. Conversation-local objects must not accidentally leak into unrelated conversations. Keep these rules lightweight, but do not leave them implicit when they affect execution.

SCORING DEFINES LOCALITY

Scoring is not only a way to rank completed answers. It gives the heap its geometry.

“Near” does not mean physically adjacent in memory. Near means likely to participate in a meaningful interaction in the current context.

Nearness should generally be relative to a proposed interaction rather than an absolute property of two objects. Conceptually:

    proximity(candidate, parameterRole, function, currentContext)

The same object may be near one parameter and distant from another. Proximity may be contextual, directional, and asymmetric.

Relevant scoring signals may include:

- Type and structural compatibility.
- Name and role agreement.
- Definition or source locality.
- Provenance and causal relatedness.
- Conversational recency.
- Semantic similarity.
- Previous success in examples or tests.
- Estimated cost and complexity.
- Expected progress toward a useful result.

Prefer local interactions. A function should not need to consider every object on the heap before acting. Locality is the primary defense against exhaustive global search and combinatorial explosion.

Allow products to inherit locality from their inputs and the function that produced them. This permits coherent pathways: local objects interact, produce nearby objects, alter the neighborhood, and enable further interactions.

Retain the components behind scores where practical. A single opaque number may guide execution, but it is not a sufficient explanation of why an interaction occurred.

THE OPEN WORLD

Treat file discovery and corpus ingestion as lazy world construction.

Directories, files, objects, token clusters, and learned associations should create locally explorable regions and routes rather than requiring one globally materialized map of the entire search space.

A useful conceptual mapping is:

- Directories are regions.
- Files are habitats or settlements.
- Related token clusters are villages.
- Transitions, references, co-occurrences, and semantic similarities are roads.
- Heap objects are artifacts and inhabitants currently present in the scene.
- The requested result is the silhouette of the artifact being sought.
- The composer is an explorer with a partial map and a local horizon.

These are architectural metaphors, not requirements to build a graphical world.

Directory traversal may reveal local regions on demand. Opening a file may reveal token neighborhoods and roads to related material. Constructing an object may open routes into previously inaccessible regions. The world can extend beyond the current horizon without being fully instantiated.

Scoring functions reshape this landscape. Some affinities behave like relatively stable terrain, such as type compatibility and provenance. Others behave like changing weather, such as conversational recency, immediate goals, resource pressure, and apparent progress.

SITUATED, NON-EXHAUSTIVE EXPLORATION

The composer should not enumerate the entire possibility space before choosing a path. It should explore from a current position with a history and a reachable horizon.

A useful metaphor is a light cone:

- The past cone is the provenance that could have produced the present heap.
- The future cone is the set of interactions currently reachable through local composition within finite resources.
- Objects outside that horizon are not necessarily unusable forever; they are presently elsewhere.
- New objects and functions can change the topology and bring previously distant possibilities within reach.

Each choice may change the heap, move the current position, and alter the future reachable set. The composer is therefore exploring a world whose accessible region depends partly on its own activity.

Non-exhaustive exploration is a feature, not a failure to implement the system properly. The goal is fruitful navigation, not a guarantee of finding the global optimum. Missed possibilities are acceptable; arbitrary or inexplicable behavior is not.

LEARN NAVIGATION, NOT MEMORIZED ROUTES

Training should primarily shape reusable navigation heuristics and scoring affinities rather than store exact routes to known responses.

The route is a trace; navigation is the learned capability.

Useful navigation behavior may include learning:

- Which regions are worth opening.
- Which files or objects deserve inspection.
- Which roads appear promising in a given context.
- When improving scores suggest continued progress.
- When a region is repetitive or exhausted.
- When to backtrack or widen the horizon.
- When a derived object opens a better route than its inputs.

Execution traces record journeys. They are not, by default, plans to replay. Caching a route may be useful as an optimization, but route memorization must not become the architecture’s primary form of intelligence.

Do not write tests that require the composer to reproduce an exact path unless that ordering is itself semantically necessary. Such tests can accidentally teach the route instead of teaching navigation.

Evaluate transfer on unseen, rearranged, or extended heaps and corpora. Moving an artifact should not necessarily destroy the composer’s ability to find it. Different journeys may reach suitable results; the choices should respond intelligibly to the terrain.

LOOPS AS HEAP EVOLUTION

A cycle is not inherently an error. A loop can emerge when functions remain or become applicable as the heap changes.

For example, a function may consume an object and produce another nearby object that makes the same function—or another function—applicable again. Repetition is driven by the evolving medium rather than by separately written loop plumbing.

A repeated function application is not necessarily redundant. Whether it makes progress depends on object identity, heap state, and the resulting change. Reapplying a function after a meaningful heap change may be productive; repeatedly evaluating an unchanged, non-progressing composition may be stalled.

Allow iteration to stop when a requested result exists, a stopping condition is satisfied, a score is sufficient, or no local interaction offers meaningful progress.

If a function returns to similar objects after the heap has changed, do not assume it has returned to the same computational point. A loop may be a spiral rather than a circle.

Keep heap changes, repeated applications, backtracking, and stopping decisions inspectable.

THE FILE-TRAINED VESSEL MACHINE

Use this architecture to build a conversational program whose behavior is learned from files.

Sample conversation files serve a role analogous to training examples or passing tests. They demonstrate desirable interactions and help calibrate language generation, scoring affinities, and navigation.

After training or indexing, the machine should be able to use readable, permitted files under configured roots as material for answering prompts. Updating the corpus should be capable of changing behavior without rewriting application control flow.

Prefer many small, focused functions, including useful operations such as:

- Tokenization and word splitting.
- Normalization, capitalization, and pluralization.
- N-gram extraction.
- Frequency and transition models.
- Markov-style candidate continuation.
- Similarity and retrieval operations.
- Candidate ranking and response assembly.
- Directory and file-region exploration.
- Provenance and locality tracking.

These are possibilities, not requirements to implement every technique at once.

Conversation examples should influence both the learned language material and, where practical, the composer’s preferences among viable compositions and routes. Avoid reducing examples to canned responses.

PRACTICAL CONSTRAINTS

- Do not call an external LLM or AI service to produce answers.
- Do not build a retrieval-only system, dialogue tree, standalone Markov demo, or fixed request → retrieve → generate pipeline.
- Avoid a central chatbot god class or large dispatcher.
- A thin entry point is fine; most behavior should emerge from small composable functions.
- Restrict file access to configured roots and handle unreadable, binary, oversized, and sensitive files safely.
- Use deterministic seeds in tests where randomness is involved.
- Use explicit resource budgets for exploration where necessary.
- Keep dependencies minimal.
- Prioritize a legible demonstration of the architecture over sophisticated language quality achieved by bypassing it.

ACCEPTANCE CRITERIA

Demonstrate at least the following:

1. A function can gain a string or numeric parameter and receive a suitable value without manually updating a registry or chain of callers.
2. Two compatible implementations can be considered as alternatives, with examples or scoring influencing the choice.
3. A nil/non-nil composition, or an equivalent behavioral-wiring scenario, can be resolved from general evidence rather than a hard-coded special case.
4. Adding a suitable object to the heap can make a new composition available without modifying a central dispatcher.
5. The same functions can produce different valid behavior when started with different heap contents.
6. Contextual scoring can make an object near one prospective interaction and distant from another.
7. An interaction can produce an object that inherits useful locality and enables a subsequent local interaction.
8. Directory or file exploration can reveal new local regions and routes without materializing the entire world in advance.
9. A useful iterative computation can emerge through repeated function application and heap evolution without an explicitly written loop.
10. A genuinely non-progressing repetition can be identified as stalled without treating every cycle as an error.
11. Training on sample conversations measurably influences subsequent responses or navigation.
12. Adding a corpus file can influence later responses after retraining, reindexing, or lazy discovery without application-code changes.
13. Navigation learned in one world can transfer to an unseen, reorganized, or extended world where replaying an exact previous route would fail.
14. Tests do not require an identical execution trace when multiple routes can validly satisfy the requested result.
15. The machine can consider multiple candidate compositions without attempting to enumerate the entire composition space.
16. A trace can show discovered regions, relevant provenance, heap changes, local candidates, scores, interactions, backtracking, and why the selected result won.
17. Changing a function signature does not cause broad manual refactoring of unrelated call sites.

DELIVERABLES

- A fresh, working implementation with a minimal interactive CLI.
- A small sample conversation corpus and file-based world.
- Automated tests, including executable examples that guide composition and navigation.
- A demonstration of lazy world discovery, inherited locality, and a productive heap-driven loop.
- At least one test involving an unseen, reorganized, or extended world that requires transferable navigation rather than route replay.
- A concise README covering setup, training/indexing, chatting, heap semantics, scoring, locality, exploration, iteration, and current limitations.
- A walkthrough of one prompt showing the initial heap neighborhood, regions discovered, roads considered, interactions performed, heap changes, scores, and why the selected response won.

Do not stop at an architectural proposal. Implement the smallest convincing version, run the tests, and identify the most valuable next extension.

The composer should not merely wire a graph. It should explore a world whose geometry it helps create.

It should not memorize where every artifact is buried. It should learn what promising ground looks like.