"""Development controls for learned compatibility, separate from final probes."""
import unittest

from vessel.model import Pair
from vessel import rank, language, induce


class ContextualRankTests(unittest.TestCase):
    def lessons(self):
        return (Pair("Please inspect the selenite channel", "Nivari signal."),
                Pair("What happens after selenite?", "Nivari signal."),
                Pair("Please inspect the basalt channel", "Orobu signal."),
                Pair("What happens after basalt?", "Orobu signal."))

    def prefer(self, pairs, prompt, preferred, other):
        weights = rank.fit(pairs)
        self.assertGreater(rank.score(weights, rank.features(pairs, prompt, (), preferred)),
                           rank.score(weights, rank.features(pairs, prompt, (), other)))
        return weights

    def test_four_rows_learn_nonce_mapping_across_unseen_input_order(self):
        pairs = self.lessons()
        self.prefer(pairs, "Inspect selenite after the channel please", "Nivari signal.", "Orobu signal.")
        self.prefer(pairs, "Inspect basalt after the channel please", "Orobu signal.", "Nivari signal.")

    def test_three_rows_do_not_reverse_mapping_to_nearer_wrong_frame(self):
        pairs = self.lessons()[:3]
        self.prefer(pairs, "What happens to the basalt channel?", "Orobu signal.", "Nivari signal.")

    def test_counterfactual_pairings_reverse_predictions_with_same_vocabulary(self):
        pairs = self.lessons()
        swapped = tuple(Pair(pair.user, "Orobu signal." if pair.assistant == "Nivari signal." else "Nivari signal.")
                        for pair in pairs)
        prompt = "Inspect selenite after the channel please"
        self.prefer(pairs, prompt, "Nivari signal.", "Orobu signal.")
        self.prefer(swapped, prompt, "Orobu signal.", "Nivari signal.")

    def test_history_correspondence_is_learned_for_same_current_input(self):
        pairs = (Pair("Continue", "Nivari signal.", ("I selected selenite", "Okay.")),
                 Pair("Continue", "Orobu signal.", ("I selected basalt", "Okay.")))
        weights = rank.fit(pairs)
        for item, expected, wrong in (("selenite", "Nivari signal.", "Orobu signal."),
                                      ("basalt", "Orobu signal.", "Nivari signal.")):
            history = ("For now I selected " + item, "Okay.")
            self.assertGreater(rank.score(weights, rank.features(pairs, "Please continue", history, expected)),
                               rank.score(weights, rank.features(pairs, "Please continue", history, wrong)))

    def test_equivalent_taught_outputs_are_not_negatives_of_each_other(self):
        pairs = (Pair("Inspect selenite", "Nivari."), Pair("Inspect selenite", "Nivari signal."),
                 Pair("Inspect basalt", "Orobu."))
        weights = rank.fit(pairs)
        wrong = rank.score(weights, rank.features(pairs, "Please inspect selenite", (), "Orobu."))
        for valid in ("Nivari.", "Nivari signal."):
            self.assertGreater(rank.score(weights, rank.features(pairs, "Please inspect selenite", (), valid)), wrong)

    def test_complete_teaching_reply_beats_wrong_echo_mixed_and_truncated_outputs(self):
        pairs = (Pair("Inspect selenite", "Nivari is the reading. The signal is stable."),
                 Pair("Inspect basalt", "Orobu is the reading. The signal is quiet."),
                 Pair("Please inspect selenite", "Nivari is the reading. The signal is stable."))
        weights = rank.fit(pairs)
        prompt, correct = "Inspect the selenite", pairs[0].assistant
        good = rank.score(weights, rank.features(pairs, prompt, (), correct))
        for bad in (pairs[1].assistant, prompt, correct + " " + pairs[1].assistant, "Nivari is the reading."):
            self.assertGreater(good, rank.score(weights, rank.features(pairs, prompt, (), bad)), bad)

    def test_induced_novel_binding_and_trace_contributions_remain_available(self):
        pairs = (Pair("I collect shells", "Tell me about shells."),
                 Pair("I collect stamps", "Tell me about stamps."))
        syntax, token_model = induce.fit(pairs), language.fit(pairs)
        weights = rank.fit(pairs, token_model, syntax)
        good = rank.features(pairs, "I collect tessellations", (), "Tell me about tessellations.", token_model, syntax)
        wrong = rank.features(pairs, "I collect tessellations", (), "Tell me about shells.", token_model, syntax)
        self.assertGreater(rank.score(weights, good), rank.score(weights, wrong))
        self.assertNotIn("paired_support", good)
        explanation = rank.describe(weights, good)
        self.assertIn("current=", explanation)
        self.assertLess(len(explanation), 1000)
        self.assertEqual(rank.fit(pairs, token_model, syntax), weights)

    def test_features_have_no_context_independent_output_attraction(self):
        pairs = self.lessons()
        measurements = rank.features(pairs, "a fresh request", (), "Nivari signal.")
        self.assertFalse(any(key.startswith("output/") for key in measurements))
        self.assertTrue(any(key.startswith("current/") for key in measurements))

    def test_missing_material_learns_uncertainty_for_a_new_unsupported_noun(self):
        pairs = (Pair("Describe the prism", "The prism is on the upper shelf."),
                 Pair("Where is the prism?", "The prism is on the upper shelf."),
                 Pair("Describe the bowl", "The bowl is on the lower shelf."),
                 Pair("Where is the bowl?", "The bowl is on the lower shelf."),
                 Pair("Where is the satchel?", "I do not have that information."),
                 Pair("Describe the cabinet", "I do not have that information."))
        weights = rank.fit(pairs)
        prompt, uncertainty = "Where is the sundial?", "I do not have that information."
        unknown = rank.features(pairs, prompt, (), uncertainty)
        for claimed in (pairs[0].assistant, pairs[2].assistant):
            self.assertGreater(rank.score(weights, unknown), rank.score(weights, rank.features(pairs, prompt, (), claimed)))
        known = rank.features(pairs, "Where is the prism?", (), pairs[0].assistant)
        self.assertGreater(known["knowledge_coverage"], unknown["knowledge_coverage"])
        self.assertTrue(any(key.startswith("missing/") for key in unknown))

    def test_visited_source_changes_support_without_a_manual_unknown_threshold(self):
        facts = ("The prism is on the upper shelf.", "The bowl is on the lower shelf.")
        pairs = (Pair("Where is the prism?", facts[0]), Pair("Where is the bowl?", facts[1]),
                 Pair(facts[0], facts[0]), Pair(facts[1], facts[1]),
                 Pair("Where is the satchel?", "I do not have that information."),
                 Pair("Describe the cabinet", "I do not have that information."))
        weights = rank.fit(pairs)
        prompt, observation = "Where is the sundial?", "The sundial is beside the north window."
        unsupported = rank.features(pairs, prompt, (), "I do not have that information.")
        supported = rank.features(pairs, prompt, (), observation, source=observation)
        self.assertGreater(supported["knowledge_coverage"], unsupported["knowledge_coverage"])
        self.assertGreater(supported["source_compatibility"], 0)
        self.assertGreater(rank.score(weights, supported), rank.score(weights, unsupported))

    def test_uncertainty_wording_is_taught_rather_than_a_builtin_response(self):
        pairs = (Pair("Where is the prism?", "The prism is on the upper shelf."),
                 Pair("Where is the bowl?", "The bowl is on the lower shelf."),
                 Pair("Where is the satchel?", "Those details are absent from this record."),
                 Pair("Describe the cabinet", "Those details are absent from this record."))
        weights = rank.fit(pairs)
        prompt = "Where is the sundial?"
        learned = rank.score(weights, rank.features(pairs, prompt, (), pairs[2].assistant))
        alternative = rank.score(weights, rank.features(pairs, prompt, (), "I do not have that information."))
        self.assertGreater(learned, alternative)

    def test_missing_or_wrong_history_does_not_license_a_taught_personal_claim(self):
        pairs = (Pair("I enjoy pottery.", "What do you enjoy about pottery?"),
                 Pair("I enjoy hiking.", "What do you enjoy about hiking?"),
                 Pair("What did I say I enjoyed?", "You said you enjoyed pottery.",
                      ("I enjoy pottery.", "What do you enjoy about pottery?")),
                 Pair("What did I say I enjoyed?", "You said you enjoyed hiking.",
                      ("I enjoy hiking.", "What do you enjoy about hiking?")),
                 Pair("Where is the satchel?", "I do not have that information."),
                 Pair("Describe the cabinet", "I do not have that information."))
        rules, audit = induce.fit(pairs), []
        weights = rank.fit(pairs, rules=rules, audit=audit)
        query = "What did I say I enjoyed?"
        for history in ((), ("Thanks.", "You're welcome.")):
            uncertain = rank.features(pairs, query, history, "I do not have that information.", rules=rules)
            claimed = rank.features(pairs, query, history, "You said you enjoyed hiking.", rules=rules)
            self.assertEqual(claimed["binding_unlicensed"], 1)
            self.assertGreater(rank.score(weights, uncertain), rank.score(weights, claimed))
        history = ("I enjoy weaving.", "What do you enjoy about weaving?")
        correct = rank.features(pairs, query, history, "You said you enjoyed weaving.", rules=rules)
        old = rank.features(pairs, query, history, "You said you enjoyed hiking.", rules=rules)
        self.assertGreater(rank.score(weights, correct), rank.score(weights, old))
        self.assertTrue(audit)
        ordinary = [entry for entry in audit if not entry["operation"].startswith("source-")]
        self.assertTrue(all(entry["query"] in {pair.user for pair in pairs} for entry in ordinary))
        self.assertTrue(all(entry["candidate"] in {pair.assistant for pair in pairs} for entry in ordinary))

    def test_overlapping_output_form_can_be_licensed_by_a_current_only_rule(self):
        first = ("I stored kites.", "You stored kites.")
        second = ("I stored drums.", "You stored drums.")
        pairs = (Pair(*first), Pair(*second), Pair("What did I store?", "You stored kites.", first),
                 Pair("What did I store?", "You stored drums.", second))
        rules = induce.fit(pairs)
        evidence = induce.binding_evidence(rules, "I stored maps.", (), "You stored maps.")
        self.assertEqual(evidence["binding_claim"], 1)
        self.assertEqual(evidence["binding_licensed"], 1)
        self.assertEqual(evidence["binding_unlicensed"], 0)

    def test_sentence_local_evidence_rejects_unrelated_appendices_across_families(self):
        pairs = (Pair("Say goodbye", "Farewell. May your journey be pleasant."),
                 Pair("It is time for a goodbye", "Farewell. May your journey be pleasant."),
                 Pair("Where is the compass?", "The compass rests on the wooden shelf. Its brass hinge opens east."),
                 Pair("Describe the compass", "The compass rests on the wooden shelf. Its brass hinge opens east."),
                 Pair("Tell me about the festival", "The festival begins near dusk. Music fills the courtyard."),
                 Pair("When does the festival happen?", "The festival begins near dusk. Music fills the courtyard."))
        token_model = language.fit(pairs)
        weights = rank.fit(pairs, token_model)
        cases = (("We should say goodbye now", pairs[0].assistant, "Music fills the courtyard."),
                 ("Please describe where the compass rests", pairs[2].assistant, "May your journey be pleasant."),
                 ("Please tell me when the festival begins", pairs[4].assistant, "The compass rests on the wooden shelf."))
        for query, correct, unrelated in cases:
            with self.subTest(query=query):
                good = rank.features(pairs, query, (), correct, token_model)
                mixed = rank.features(pairs, query, (), correct+" "+unrelated, token_model)
                truncated = rank.features(pairs, query, (), correct.split(". ")[0]+".", token_model)
                self.assertGreater(rank.score(weights, good), rank.score(weights, mixed))
                self.assertGreater(rank.score(weights, good), rank.score(weights, truncated))
                self.assertIn("unit_min_gain", good)


if __name__ == "__main__":
    unittest.main()
