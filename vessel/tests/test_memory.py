"""Outcome checks for learned active context; not final conversation evidence."""
from dataclasses import replace
import json
import unittest

from vessel import induce, memory
from vessel.model import Pair
from vessel.model import fit as fit_model
from vessel.corpus import Corpus, Document
from vessel.app import answer, composer
from vessel.flow import Prompt, Request, respond


def teaching():
    first = ("I enjoy pottery.", "What do you enjoy about pottery?")
    second = ("I enjoy hiking.", "What do you enjoy about hiking?")
    query = "What did I say I enjoyed?"
    return (Pair(*first), Pair(*second),
            Pair(query, "You said you enjoyed pottery.", first),
            Pair(query, "You said you enjoyed hiking.", second),
            Pair("Thanks for your help.", "You're welcome."),
            Pair("Let's pause.", "We can continue later."),
            Pair("Where is mint?", "Mint prefers shade."))


class LearnedMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = teaching()
        cls.rules = induce.fit(cls.pairs)
        cls.policy = memory.fit(cls.pairs, cls.rules)

    def test_relevant_detail_is_recalled_after_multiple_distractors(self):
        detail = ("I enjoy weaving.", "What do you enjoy about weaving?")
        filler = ("Thanks for your help.", "You're welcome.", "Let's pause.", "We can continue later.")
        ledger = detail+filler
        selected = memory.select(self.policy, "What did I say I enjoyed?", ledger)
        self.assertEqual(selected.history, detail)
        self.assertTrue(any(r.text == "You said you enjoyed weaving." for r in induce.apply(self.rules,
                        "What did I say I enjoyed?", selected.history)))
        self.assertEqual(ledger, detail+filler)

    def test_later_relevant_value_wins_even_with_a_more_recent_distractor(self):
        older = ("I enjoy pottery.", "What do you enjoy about pottery?")
        newer = ("I enjoy weaving.", "What do you enjoy about weaving?")
        filler = ("Let's pause.", "We can continue later.")
        selected = memory.select(self.policy, "What did I say I enjoyed?", older+filler+newer+filler)
        self.assertEqual(selected.history, newer)

    def test_filler_is_not_retained_as_active_context(self):
        ledger = ("Thanks for your help.", "You're welcome.", "Let's pause.", "We can continue later.")
        selected = memory.select(self.policy, "What did I say I enjoyed?", ledger)
        self.assertEqual(selected.history, ())
        self.assertEqual(selected.retained_indices, ())

    def test_retention_does_not_depend_on_current_query_but_recall_does(self):
        ledger = ("I enjoy weaving.", "What do you enjoy about weaving?")
        relevant = memory.select(self.policy, "What did I say I enjoyed?", ledger)
        unrelated = memory.select(self.policy, "Where is mint?", ledger)
        self.assertEqual(relevant.retained_indices, unrelated.retained_indices)
        self.assertEqual(unrelated.history, ())

    def test_conversation_ledgers_are_isolated(self):
        first = memory.select(self.policy, "What did I say I enjoyed?", ("I enjoy weaving.", "What do you enjoy about weaving?"))
        second = memory.select(self.policy, "What did I say I enjoyed?", ("Thanks for your help.", "You're welcome."))
        self.assertTrue(first.history)
        self.assertEqual(second.history, ())

    def test_shuffled_outcomes_remove_executable_retention_evidence(self):
        shuffled = tuple(replace(pair, assistant=("You said you enjoyed hiking." if pair.assistant == "You said you enjoyed pottery."
                           else "You said you enjoyed pottery.")) if pair.history else pair for pair in self.pairs)
        policy = memory.fit(shuffled, self.rules)
        selected = memory.select(policy, "What did I say I enjoyed?", ("I enjoy weaving.", "What do you enjoy about weaving?"))
        self.assertEqual(selected.history, ())

    def test_derived_episodes_and_score_components_are_auditable(self):
        kinds = {episode.kind for episode in self.policy.episodes}
        self.assertIn("delay", kinds)
        self.assertIn("latest-relevant-value-and-delay", kinds)
        self.assertTrue(all(episode.sources for episode in self.policy.episodes))
        selected = memory.select(self.policy, "What did I say I enjoyed?", ("I enjoy weaving.", "What do you enjoy about weaving?"))
        self.assertTrue(selected.decisions[0].keep_components)
        self.assertTrue(selected.decisions[0].recall_components)

    def test_json_roundtrip_and_finite_retention_budget(self):
        restored = memory.decode(json.loads(json.dumps(memory.encode(self.policy))))
        self.assertEqual(restored, self.policy)
        ledger = ("I enjoy weaving.", "What do you enjoy about weaving?") * 20
        selected = memory.select(replace(restored, max_retained=3, max_pairs=5), "What did I say I enjoyed?", ledger)
        self.assertLessEqual(len(selected.retained_indices), 3)
        self.assertLessEqual(len(selected.decisions), 5)

    def test_different_teaching_rules_change_what_can_be_retained_and_recalled(self):
        first = ("My parcel contains kites.", "You packed kites.")
        second = ("My parcel contains drums.", "You packed drums.")
        pairs = (Pair(*first), Pair(*second), Pair("What did I pack?", "You packed kites.", first),
                 Pair("What did I pack?", "You packed drums.", second), Pair("Thank you.", "You're welcome."))
        rules = induce.fit(pairs)
        policy = memory.fit(pairs, rules)
        novel = ("My parcel contains lake maps.", "You packed lake maps.")
        selected = memory.select(policy, "What did I pack?", novel+("Thank you.", "You're welcome."))
        self.assertEqual(selected.history, novel)
        self.assertTrue(any(reply.text == "You packed lake maps." for reply in induce.apply(rules, "What did I pack?", selected.history)))


class MemoryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = teaching() + (Pair("Where is the satchel?", "I do not have that information."),
                              Pair("Describe the cabinet", "I do not have that information."))
        rows = "\n".join(json.dumps({"user": p.user, "assistant": p.assistant, "history": list(p.history)}) for p in pairs)
        cls.model = fit_model(Corpus((Document("lessons.jsonl", rows),), (), ()))

    def test_app_uses_one_projected_policy_and_one_situated_prompt_for_delayed_detail(self):
        detail = ("I enjoy weaving.", "What do you enjoy about weaving?")
        filler = ("Thanks for your help.", "You're welcome.", "Let's pause.", "We can continue later.")
        search = answer(self.model, "What did I say I enjoyed?", history=detail+filler)
        self.assertEqual(search.choose().value, "You said you enjoyed weaving.")
        prompts = [node.value for node in search.nodes if node.active and isinstance(node.value, Prompt)]
        self.assertEqual(len({id(prompt) for prompt in prompts}), 1)
        self.assertEqual(prompts[0].history, detail)
        policies = [node.value for node in search.nodes if node.active and isinstance(node.value, memory.Policy)]
        self.assertTrue(policies)
        self.assertTrue(all(policy is self.model.memory for policy in policies))

    def test_app_corrected_value_wins_after_filler(self):
        history = ("I enjoy pottery.", "What do you enjoy about pottery?", "I enjoy weaving.",
                   "What do you enjoy about weaving?", "Let's pause.", "We can continue later.")
        self.assertEqual(answer(self.model, "What did I say I enjoyed?", history=history).choose().value,
                         "You said you enjoyed weaving.")

    def test_app_does_not_misattribute_teaching_values_without_supporting_history(self):
        for history in ((), ("Thanks for your help.", "You're welcome.")):
            reply = answer(self.model, "What did I say I enjoyed?", history=history).choose().value
            self.assertEqual(reply, "I do not have that information.")
        self.assertTrue(self.model.ranking_sources)

    def test_relocated_raw_inputs_preserve_learned_context_selection(self):
        history = ("I enjoy weaving.", "What do you enjoy about weaving?",
                   "Let's pause.", "We can continue later.")
        query = "What did I say I enjoyed?"
        usual = answer(self.model, query, history=history).choose().value
        relocated = composer(self.model).explore(respond,
            {"a_prior_body_of_knowledge": self.model, "the_current_situation": Request(query, history)})
        self.assertEqual(relocated.choose().value, usual)
        self.assertIn("weaving", usual.lower())
        contexts = [node.value for node in relocated.nodes if node.active and isinstance(node.value, Prompt)]
        self.assertTrue(contexts)
        self.assertTrue(all(context.history == history[:2] for context in contexts))


if __name__ == "__main__":
    unittest.main()
