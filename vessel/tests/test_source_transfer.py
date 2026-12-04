"""Visible development controls for source binding beyond training vocabulary."""
import unittest

from vessel import curriculum, induce, language, rank
from vessel.model import Pair
from vessel.text import words


class SourceTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = (Pair("Where is the compass kept?", "The compass rests inside the oak cabinet."),
                     Pair("Where is the kettle kept?", "The kettle rests beside the stone basin."),
                     Pair("When does the fair begin?", "The fair begins on Tuesday."),
                     Pair("When does the market begin?", "The market begins on Friday."),
                     Pair("Describe the kite emblem", "The kite emblem contains three circles."),
                     Pair("Describe the drum emblem", "The drum emblem contains five squares."),
                     Pair("Where is the satchel kept?", "Those details are absent from this record."),
                     Pair("Describe the cabinet emblem", "Those details are absent from this record."),
                     Pair("I collect shells", "Tell me about shells."),
                     Pair("I collect stamps", "Tell me about stamps."),
                     Pair("Hello there", "Hello. It is good to see you."),
                     Pair("Hi, are you around?", "Hello. I'm here."))
        cls.rules = induce.fit(cls.pairs)
        cls.language = language.fit(cls.pairs, epochs=10)
        cls.audit = []
        cls.weights = rank.fit(cls.pairs, cls.language, cls.rules, audit=cls.audit)

    def score(self, query, candidate, source=""):
        return rank.score(self.weights, rank.features(self.pairs, query, (), candidate,
                                                      self.language, self.rules, source))

    def test_novel_source_bindings_outrank_stale_taught_outcomes_across_families(self):
        cases = (("Where is the sextant kept?", "The sextant rests beneath the attic beams.", self.pairs[0].assistant),
                 ("When does the recital begin?", "The recital begins on Saturday.", self.pairs[2].assistant),
                 ("Describe the lynx emblem", "The lynx emblem contains eight spirals.", self.pairs[4].assistant),
                 ("What is the observatory reading?", "observatory.reading: 47", self.pairs[4].assistant))
        for query, correct, stale in cases:
            with self.subTest(query=query):
                self.assertGreater(self.score(query, correct, correct), self.score(query, stale, correct))
                self.assertGreater(self.score(query, correct, correct), self.score(query, stale))

    def test_changed_source_changes_preferred_claim_and_absence_does_not_invent_evidence(self):
        query = "When does the recital begin?"
        first, second = "The recital begins on Saturday.", "The recital begins on Sunday."
        self.assertGreater(self.score(query, first, first), self.score(query, second, first))
        self.assertGreater(self.score(query, second, second), self.score(query, first, second))
        self.assertGreater(self.score(query, first, first), self.score(query, first))
        # Uncertainty wording and its conversational use come from the supplied
        # examples. This does not assert uncertainty transfer to every frame.
        query, claim = "Where is the sextant kept?", "The sextant rests beneath the attic beams."
        unsupported = "Those details are absent from this record."
        self.assertGreater(self.score(query, unsupported), self.score(query, claim))
        unrelated = "The recital begins on Saturday."
        self.assertGreater(self.score(query, unsupported, unrelated), self.score(query, claim, unrelated))

    def test_induced_current_binding_remains_available_without_a_file(self):
        query, correct = "I collect tessellations", "Tell me about tessellations."
        self.assertGreater(self.score(query, correct), self.score(query, "Tell me about shells."))

    def test_query_gain_holds_the_observed_source_fixed(self):
        class SourceOnly:
            def likelihood(self, text, prompt="", history=(), source=""):
                return -1. if source else -9.
        text = "Unrelated material is observed. Another sentence is available."
        for source in ("", text):
            with self.subTest(source=bool(source)):
                measured = rank.features(self.pairs, "A different query", (), text, SourceOnly(), source=source)
                self.assertEqual(measured["information_gain"], 0.)
                self.assertEqual(measured["unit_min_gain"], 0.)

    def test_input_and_history_vocabulary_are_known_without_becoming_answer_knowledge(self):
        pairs = (Pair("Neral, can we talk?", "We can talk."),
                 Pair("Neral, are you available?", "I am available."),
                 Pair("Continue", "We can talk.", ("Vespen", "An earlier reply.")))
        for cue in ("Neral", "Vespen"):
            source = cue+" appears in an unrelated archived transcript."
            measured = rank.features(pairs, cue, (), source, source=source)
            self.assertEqual(measured["source_unfamiliar_binding"], 0.)
            self.assertEqual(rank.features(pairs, cue, (), "We can talk.")["knowledge_coverage"], 0.)
        source = "A previously unseen word, Caldrin, appears here."
        self.assertGreater(rank.features(pairs, "Caldrin", (), source, source=source)["source_unfamiliar_binding"], 0.)

    def test_new_observation_can_answer_a_noun_seen_previously_only_in_an_unsupported_query(self):
        query, observed = "Where is the satchel kept?", "The satchel rests under the crimson stairs."
        uncertain = "Those details are absent from this record."
        self.assertGreater(self.score(query, uncertain), self.score(query, observed))
        self.assertGreater(self.score(query, observed, observed), self.score(query, uncertain, observed))

    def test_familiar_rebindings_require_existing_input_frames_and_record_the_replaced_relation(self):
        exercises = curriculum.source_rebindings(self.pairs, budget=8)
        self.assertTrue(exercises)
        self.assertEqual(exercises, curriculum.source_rebindings(self.pairs, budget=8))
        self.assertLessEqual(len(exercises), 8)
        known_outputs = {word for pair in self.pairs for word in words(pair.assistant)}
        for row in exercises:
            original, prior = self.pairs[row.source_index], self.pairs[row.displaced_index]
            self.assertEqual(row.operation, "source-rebound")
            self.assertEqual(words(row.query), words(prior.user))
            self.assertEqual(row.alternative, prior.assistant)
            self.assertEqual(row.source, row.candidate)
            self.assertEqual(row.alternative_source, row.candidate)
            self.assertEqual(len(row.substitutions), 1)
            old, new = row.substitutions[0]
            self.assertIn(old, words(original.assistant))
            self.assertIn(new, words(prior.user))
            self.assertNotIn(new, known_outputs)
        self.assertEqual(curriculum.source_rebindings(self.pairs, budget=0), ())

    def test_wrong_reply_does_not_become_relevant_because_its_own_source_exists(self):
        cases = (("Where is the compass kept?", self.pairs[0].assistant, self.pairs[2].assistant),
                 ("When does the fair begin?", self.pairs[2].assistant, self.pairs[0].assistant),
                 ("Describe the kite emblem", self.pairs[4].assistant, self.pairs[3].assistant),
                 ("Hello, is anyone here?", self.pairs[10].assistant,
                  "An atlas records that quartz crystals grow beside warm springs."))
        for query, correct, wrong in cases:
            with self.subTest(query=query):
                self.assertGreater(self.score(query, correct), self.score(query, wrong, wrong))

    def test_source_distractors_preserve_taught_context_and_exclude_valid_alternatives(self):
        pairs = self.pairs+(Pair("Hello there", "Hello. I'm here."),)
        exercises = curriculum.source_distractors(pairs, seed=7, budget=12)
        self.assertEqual(exercises, curriculum.source_distractors(pairs, seed=7, budget=12))
        self.assertLessEqual(len(exercises), 12)
        self.assertTrue(exercises)
        for exercise in exercises:
            original, wrong = pairs[exercise.source_index], pairs[exercise.displaced_index]
            self.assertEqual(exercise.operation, "source-irrelevant")
            self.assertEqual(exercise.query, original.user)
            self.assertEqual(exercise.candidate, original.assistant)
            self.assertEqual(exercise.history, original.history)
            self.assertEqual(exercise.alternative, wrong.assistant)
            self.assertEqual(exercise.alternative_source, wrong.assistant)
            self.assertFalse(exercise.substitutions)
            permitted = {pair.assistant for pair in pairs if (pair.user, pair.history) == (original.user, original.history)}
            self.assertNotIn(exercise.alternative, permitted)

    def test_observing_extra_material_does_not_require_copying_the_entire_source(self):
        cases = (("Where is the sextant kept?", "The sextant rests beneath the attic beams.",
                  "The recital begins on Saturday."),
                 ("What is the observatory reading?", "observatory.reading: 47",
                  "annex.measurement: 92; access.enabled: true"))
        for query, answer, unrelated in cases:
            with self.subTest(query=query):
                expanded = answer+"; "+unrelated
                self.assertGreater(self.score(query, answer, expanded), self.score(query, expanded, expanded))

    def test_source_counterfactuals_are_bounded_reproducible_rank_only_and_audited(self):
        exercises = curriculum.source_counterfactuals(self.pairs, seed=7, budget=12)
        self.assertEqual(exercises, curriculum.source_counterfactuals(self.pairs, seed=7, budget=12))
        self.assertLessEqual(len(exercises), 12)
        self.assertTrue(exercises)
        taught = {term for pair in self.pairs for term in words(pair.user + " " + pair.assistant)}
        for exercise in exercises:
            self.assertEqual(exercise.collection, "supplied rank-training sequence")
            self.assertTrue(exercise.substitutions)
            self.assertTrue(any(new not in taught for _, new in exercise.substitutions))
            self.assertIn(exercise.operation, {"source-renamed", "source-value-changed", "source-removed", "source-displaced", "source-expanded"})
            self.assertIn(exercise.source_index, range(len(self.pairs)))
        records = [entry for entry in self.audit if entry["operation"].startswith("source-")]
        self.assertTrue(records)
        self.assertTrue(all("source" in entry and "substitutions" in entry for entry in records))
        # Synthetic names teach rank relations only; they do not become known
        # language tokens, available facts, induced rules or authored examples.
        self.assertFalse(any(new in self.language.vocabulary for entry in exercises for _, new in entry.substitutions))


if __name__ == "__main__":
    unittest.main()
