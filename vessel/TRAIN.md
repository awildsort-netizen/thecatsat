Implement a minimal observational fixed-point experiment for the vessel.

The vessel should be able to reabsorb its own source, marked training tests, templates, and persisted state, then reveal whether its behavior stabilizes, improves, drifts, or oscillates.

TRAINING SOURCE

Introduce @train or an equivalent marker.

Marked tests are both executable examples and world material. Their source, variable names, literals, formatted strings, assertions, and successful journeys may enter the heap with provenance. Unmarked tests remain held out and invisible to training.

Support source-derived templates with literal text and variable slots. An ordinary request such as:

    render(template: Template) -> String

should let the composer satisfy slots from nearby heap objects.

Use structured source to identify slots where possible. For plain string assertions, infer candidate slots by aligning known values with expected substrings, retaining ambiguity where necessary.

Training on “Ada” must transfer to an unseen value such as “Joel.” Do not confuse answer retrieval with template learning.

SELF-CYCLES

Define one self-cycle as reabsorbing permitted source and marked examples, refining the vessel’s artifacts and affinities, reconstructing state through composed JSON reading/writing where available, and then running held-out observations.

Compare observations, not exact heaps or journeys. Routes, object identities, and traces may differ while capabilities remain equivalent.

Run at least two cycles and retain traces and snapshots. Adding new source or examples may move the fixed point; stability must not mean freezing the world.

NORMALIZATION AND OSCILLATION

Treat self-training as a rewrite system over text, code, templates, and heap artifacts.

Define normal forms where they are meaningful: semantic JSON values, deduplicated source artifacts, equivalent templates, normalized observations, and code structure where a reliable representation exists. Do not impose textual sameness when only observational equivalence matters.

Oscillation is first-class behavior. Track rewrites and provenance sufficiently to recognize forms such as:

    A → B → A
    code appears → disappears → reappears
    template splits → merges → splits
    text reproduces itself with another copy each cycle

Self-reproducing text may be a legitimate fixed point rather than a duplication bug. Code disappearing during an index rebuild may differ from code repeatedly vanishing from the active world. Preserve those distinctions.

Detect recurring normalized states and report the cycle. Do not suppress oscillation by arbitrarily choosing one form, hiding artifacts, or stopping the world from changing. Where several forms remain compatible, retain the ambiguity.

Reingesting unchanged source should not endlessly create new semantic artifacts. Repeated training should not inflate affinities merely because the same example was seen again.

MEASUREMENT

Held-out observations determine correctness. Stability alone proves nothing: a vessel can stabilize while wrong.

Classify the result as stable, improving, drifting, oscillating, or blocked, with supporting traces. A precise oscillation or drift report is a successful diagnostic result.

Keep source reabsorption, template transfer, snapshot round trips, warm reconstruction, cold bootstrap, and composer self-hosting as separate claims.

Deliver the smallest composer-driven experiment that demonstrates these ideas, together with a concise report of its normal forms, observed cycles, held-out results, and remaining trusted machinery.

The system should not merely reproduce itself. It should reabsorb its own description and reveal whether its rewrite dynamics have a meaningful normal form.
