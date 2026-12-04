"""Reproducible measurements and walkthrough: python -m vessel.demo [OUTPUT]."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

from . import Composer, Heap, examples, learning
from .app import answer, train
from .corpus import read, Corpus, Document
from .model import fit, Model


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("vessel/run")
    output.mkdir(parents=True, exist_ok=True)
    corpus = read([Path(__file__).parent / "samples"])
    model, replays = train(corpus)
    training = Composer(learning, max_depth=8, max_calls=64).explore(Model, {"corpus": corpus}, stop=lambda _: True)
    prompt = "What soil does rosemary prefer?"
    search = answer(model, prompt)
    novel_prompt = "I am working on a crystal windmill."
    novel = answer(model, novel_prompt)
    cycle_heap = Heap()
    cycle_heap.add("state", examples.RootState(1., 2.))
    cycle = Composer(examples, max_depth=16).explore(examples.root, heap=cycle_heap, stop=lambda _: True)

    plain = Document("plain.txt", "Welcome. The forest grows slowly.")
    before = fit(Corpus((plain,), (), ()))
    after, _ = train(Corpus((plain, Document("teaching.jsonl",
        '{"user":"hello","assistant":"Welcome aboard the silver vessel."}')), (), ()))
    teaching = {"prompt": "hello", "before": answer(before, "hello").choose().value,
                "after": answer(after, "hello").choose().value,
                "log_likelihood_before": before.likelihood("Welcome aboard the silver vessel."),
                "log_likelihood_after": after.likelihood("Welcome aboard the silver vessel.")}
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        (directory / "first.txt").write_text("The observatory opens at dusk.", encoding="utf-8")
        old, _ = train(read([directory]))
        (directory / "new.txt").write_text("The observatory telescope is named Skylark.", encoding="utf-8")
        new, _ = train(read([directory]))
        question = "What is the observatory telescope named?"
        update = {"prompt": question, "before": answer(old, question).choose().value,
                  "after": answer(new, question).choose().value}

    result = {"prompt": prompt, "selected": search.choose().value, "search": search.explain(),
              "cycle_result": cycle.choose().value, "cycle": cycle.explain(),
              "training_heap": training.explain(),
              "novel_prompt": novel_prompt, "novel_selected": novel.choose().value, "novel_search": novel.explain(),
              "conversation_training": teaching, "corpus_update": update,
              "training_replays": replays, "preferences": model.preferences}
    (output / "trace.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# Recorded walkthrough", "", "Regenerate with `python3 -m vessel.demo` from the repository root.", "",
             f"Prompt: **{prompt}**", "", "| Candidate composition | Score | Response |", "| --- | ---: | --- |"]
    for candidate in search.candidates:
        route = " → ".join(k.rsplit(".", 1)[-1] for k in candidate.route)
        lines.append(f"| {route} | {candidate.score:.5f} | {candidate.value} |")
    counts = Counter(event["kind"] for event in search.events)
    winner = search.choose()
    lines += ["", f"Selected: **{winner.value}**", "",
              "This is the highest-scoring candidate under the learned preference model and generic "
              "binding evidence. The terms below record the actual feature values and learned coefficients; "
              "the table records competing outputs, including poor ones.", "",
              "Winner's argument and route evidence:", ""]
    lines.extend(f"- `{item}`" for item in winner.evidence)
    lines += ["", f"The heap executed {counts['apply']} applications, including {counts['reenter']} productive re-entries "
              f"while building continuations; {counts['stall']} branches reached repeated states. "
              f"The trace records {counts['neighborhood']} changed parameter neighborhoods. "
              "These are relational scores for this context, not distances between storage addresses.", "",
              "## A learned new combination", "", f"Prompt: `{novel_prompt}`", "",
              f"Selected: `{novel.choose().value}`", "",
              "The detail is absent from the teaching material. Multiple examples induced the shared "
              "transformation and its linked variable; no response in code names this detail. The heap trace "
              "shows the rule's supporting examples, variable binding, candidate neighbors, scores and selected composition. "
              "This is systematic sequence transfer; it does not establish understanding of arbitrary paraphrases.", "",
              "## A useful numerical cycle", "", "The same composer discovers `refine(RootState) → RootState` and "
              "`root(RootState) → float`. Neither function contains a loop, and no edge is registered. "
              "Each estimate added to the heap makes another refinement possible:", ""]
    states = [n.value.estimate for n in cycle.nodes if isinstance(n.value, examples.RootState)]
    lines += ["`" + " → ".join(f"{s:.12g}" for s in states) + "`", "",
              f"Result: `{cycle.choose().value!r}`. The goal checks the residual against the state's tolerance; "
              "the caller's stop predicate ends exploration at the first converged root. The initial object remains available.", "",
              "## Measured file influence", "",
              f"Conversation training, prompt `{teaching['prompt']}`: `{teaching['before']}` → `{teaching['after']}`. "
              f"Mean token log likelihood of the taught reply: {teaching['log_likelihood_before']:.4f} → {teaching['log_likelihood_after']:.4f}.", "",
              f"Adding one file and retraining, prompt `{update['prompt']}`: `{update['before']}` → `{update['after']}`.", "",
              f"Sample conversation replays found an exact candidate for {sum(r['exact'] > 0 for r in replays)}/{len(replays)} examples. "
              "These replays train preferences; they are not a held-out accuracy score. Controlled tests separately use unseen "
              "inputs for composition learning and the added-file question. This is a mechanism demonstration, not evidence "
              "of general conversational competence.", "", "`trace.json` includes every candidate, application, object handle, "
              "parent dependency, neighborhood proximity, score, rejection, re-entry and stopping decision. "
              "It also includes model construction through discovered learning capabilities. "
              "The walkthrough is development evidence; independent frozen conversations are evaluated separately.", ""]
    (output / "walkthrough.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
