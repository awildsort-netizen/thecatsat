from dataclasses import dataclass
import json
import unittest

from vessel.induce import apply, fit, encode, decode


@dataclass(frozen=True)
class Pair:
    user: str
    assistant: str
    history: tuple[str, ...] = ()


class InductionTests(unittest.TestCase):
    def test_new_vocabulary_and_original_case_transfer(self):
        rules = fit((Pair("I enjoy pottery", "What do you enjoy about pottery?"),
                     Pair("I enjoy hiking", "What do you enjoy about hiking?")))
        results = apply(rules, "I enjoy Taiko drumming")
        self.assertEqual([r.text for r in results], ["What do you enjoy about Taiko drumming?"])
        self.assertEqual(results[0].support, 2)
        self.assertIn("Taiko drumming", results[0].bindings.values())
        self.assertIn("->", results[0].rule)

    def test_two_correlated_slots_can_reorder(self):
        rules = fit((Pair("My cat is named Luna", "Luna is a cat."),
                     Pair("My dog is named Milo", "Milo is a dog.")))
        result = apply(rules, "My hamster is named Moss")
        self.assertEqual([r.text for r in result], ["Moss is a hamster."])

    def test_counterfactual_teaching_changes_the_generated_template(self):
        a = fit((Pair("I collect shells", "Tell me about shells."),
                 Pair("I collect stamps", "Tell me about stamps.")))
        b = fit((Pair("I collect shells", "Why did you choose shells?"),
                 Pair("I collect stamps", "Why did you choose stamps?")))
        self.assertEqual(apply(a, "I collect meteorites")[0].text, "Tell me about meteorites.")
        self.assertEqual(apply(b, "I collect meteorites")[0].text, "Why did you choose meteorites?")

    def test_generic_case_operation_is_learned_from_outputs(self):
        rules = fit((Pair("Please echo pear", "PEAR"), Pair("Please echo plum", "PLUM")))
        self.assertEqual(apply(rules, "Please echo Quince")[0].text, "QUINCE")

    def test_history_correlated_variable_is_learned(self):
        rules = fit((Pair("What name did I give?", "Your name is Iris.", ("My name is Iris", "Hello Iris.")),
                     Pair("What name did I give?", "Your name is Leon.", ("My name is Leon", "Hello Leon."))))
        results = apply(rules, "What name did I give?", ("My name is Zinnia", "Hello Zinnia."))
        self.assertEqual(results[0].text, "Your name is Zinnia.")
        # Correlated repetitions become equality constraints, so inconsistent
        # historical names cannot silently choose one of the two speakers.
        self.assertEqual(apply(rules, "What name did I give?", ("My name is Zinnia", "Hello Violet.")), ())
        rules = fit((Pair("What name did I give?", "Your name is Iris.", ("My name is Iris", "Okay.")),
                     Pair("What name did I give?", "Your name is Leon.", ("My name is Leon", "Okay."))))
        self.assertEqual(apply(rules, "What name did I give?", ("My name is Zinnia", "Okay."))[0].text,
                         "Your name is Zinnia.")

    def test_conflicting_teaching_outcome_invalidates_rule(self):
        pairs = (Pair("I enjoy pottery", "What do you enjoy about pottery?"),
                 Pair("I enjoy hiking", "What do you enjoy about hiking?"),
                 Pair("I enjoy swimming", "Water is pleasant."))
        self.assertEqual(apply(fit(pairs), "I enjoy painting"), ())

    def test_unsupported_single_example_and_ambiguous_slots_are_rejected(self):
        self.assertEqual(fit((Pair("I enjoy pottery", "What do you enjoy about pottery?"),)), ())
        rules = fit((Pair("My red box is red", "red"), Pair("My blue box is blue", "blue")))
        self.assertEqual(apply(rules, "My green box is yellow"), ())
        self.assertEqual(fit((Pair("hello", "welcome"), Pair("goodbye", "farewell"))), ())

    def test_json_rule_roundtrip_is_data_only(self):
        rules = fit((Pair("I enjoy pottery", "What do you enjoy about pottery?"),
                     Pair("I enjoy hiking", "What do you enjoy about hiking?")))
        recovered = decode(json.loads(json.dumps(encode(rules))))
        self.assertEqual(recovered, rules)
        self.assertEqual(apply(recovered, "I enjoy fencing")[0].text, "What do you enjoy about fencing?")

    def test_unrelated_prompt_has_no_induced_answer(self):
        rules = fit((Pair("I enjoy pottery", "What do you enjoy about pottery?"),
                     Pair("I enjoy hiking", "What do you enjoy about hiking?")))
        self.assertEqual(apply(rules, "How much sunlight does mint need?"), ())

    def test_source_orthography_is_normalized_without_changing_copied_spelling(self):
        rules = fit((Pair("I enjoy pottery.", "What do you enjoy about pottery?"),
                     Pair("I enjoy hiking!", "What do you enjoy about hiking?")))
        self.assertEqual(apply(rules, "i ENJOY Taiko drumming")[0].text,
                         "What do you enjoy about Taiko drumming?")

    def test_input_size_budget_rejects_huge_unknown_utterance(self):
        rules = fit((Pair("I enjoy pottery", "What do you enjoy about pottery?"),
                     Pair("I enjoy hiking", "What do you enjoy about hiking?")))
        self.assertEqual(apply(rules, "I enjoy " + "word " * 500), ())


if __name__ == "__main__":
    unittest.main()
