# Recorded walkthrough

Regenerate with `python3 -m vessel.demo` from the repository root.

Prompt: **What soil does rosemary prefer?**

| Candidate composition | Score | Response |
| --- | ---: | --- |
| evidence → passages → quote → respond | 2.28754 | Rosemary prefers sunlight and well drained soil. |
| evidence → passages → combine → respond | 2.27482 | Rosemary prefers sunlight and well drained soil. |
| begin → extend → finish → respond | 1.41915 | What do you enjoy about pottery. |
| begin → extend → finish → respond | 1.39569 | What do you enjoy about pottery. |

Selected: **Rosemary prefers sunlight and well drained soil.**

This is the highest-scoring candidate under the learned preference model and generic binding evidence. The terms below record the actual feature values and learned coefficients; the table records competing outputs, including poor ones.

Winner's argument and route evidence:

- `type:+1`
- `locality:+0.1`
- `body-uses-text:+0.1`
- `learned candidate preference paired_support=0.185*0.494, input_overlap=0.379*0.458, repeat=0.000*-0.984, length=0.520*1.691, induced_support=0.000*2.329, conditional=-0.100*6.332, information_gain=-0.014*1.938:+0.483029`
- `not a filesystem region:+0`
- `inherited-proximity:+0.408702`
- `examples:+0.275808`
- `result:+0`

The heap executed 29 applications, including 9 productive re-entries while building continuations; 3 branches reached repeated states. The trace records 97 changed parameter neighborhoods. These are relational scores for this context, not distances between storage addresses.

## A learned new combination

Prompt: `I am working on a crystal windmill.`

Selected: `What is the next step for your crystal windmill?`

The detail is absent from the teaching material. Multiple examples induced the shared transformation and its linked variable; no response in code names this detail. The heap trace shows the rule's supporting examples, variable binding, candidate neighbors, scores and selected composition. This is systematic sequence transfer; it does not establish understanding of arbitrary paraphrases.

## A useful numerical cycle

The same composer discovers `refine(RootState) → RootState` and `root(RootState) → float`. Neither function contains a loop, and no edge is registered. Each estimate added to the heap makes another refinement possible:

`1 → 1.5 → 1.41666666667 → 1.41421568627 → 1.41421356237`

Result: `1.4142135623746899`. The goal checks the residual against the state's tolerance; the caller's stop predicate ends exploration at the first converged root. The initial object remains available.

## Measured file influence

Conversation training, prompt `hello`: `Welcome.` → `The forest grows slowly. Welcome aboard the silver vessel.`. Mean token log likelihood of the taught reply: -8.6248 → -0.5158.

Adding one file and retraining, prompt `What is the observatory telescope named?`: `The observatory opens at dusk.` → `The observatory telescope is named Skylark.`.

Sample conversation replays found an exact candidate for 59/61 examples. These replays train preferences; they are not a held-out accuracy score. Controlled tests separately use unseen inputs for composition learning and the added-file question. This is a mechanism demonstration, not evidence of general conversational competence.

`trace.json` includes every candidate, application, object handle, parent dependency, neighborhood proximity, score, rejection, re-entry and stopping decision. It also includes model construction through discovered learning capabilities. The walkthrough is development evidence; independent frozen conversations are evaluated separately.
