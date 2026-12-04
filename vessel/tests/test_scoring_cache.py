"""Memoized measurements preserve outcomes and observed context dependencies."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from vessel import Composer, Heap, induce, language, rank
from vessel import flow
from vessel.compose import Fit
from vessel.corpus import Document
from vessel.flow import Draft, Prompt, respond, response_fit
from vessel.model import Model, Pair
from vessel.tests.test_compose import module


class ScoringCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = (Pair("I collect shells", "Tell me about shells."),
                     Pair("I collect stamps", "Tell me about stamps."),
                     Pair("Where is the prism?", "The prism is on the upper shelf."),
                     Pair("Where is the satchel?", "Those details are absent from this record."))
        cls.rules = induce.fit(cls.pairs)
        cls.language = language.fit(cls.pairs, epochs=3)
        cls.weights = rank.fit(cls.pairs, cls.language, cls.rules)
        cls.model = Model(tuple(Document(str(i), p.assistant) for i, p in enumerate(cls.pairs)),
                          cls.pairs, {}, {}, {}, (), cls.language, cls.weights, cls.rules)

    def test_shared_measurements_preserve_all_features_units_and_scores(self):
        prepared, cache = rank.prepare(self.pairs), {}
        situations = (("I collect tessellations", (), "Tell me about tessellations.", "", ()),
                      ("Where is the prism?", (), "The prism is on the upper shelf.", "", ()),
                      ("Where is the sundial?", (), "The sundial is beside the window. It faces east.",
                       "The sundial is beside the window. It faces east.", ()),
                      ("Where is the prism?", ("A prior turn", "An older answer."),
                       "The prism is on the upper shelf.", "", ("A prior turn", "An older answer.")))
        original = language.Language.likelihood
        with patch.object(language.Language, "likelihood", autospec=True, side_effect=original) as likelihood:
            for prompt, history, text, source, ledger in situations:
                fresh = rank.features(self.pairs, prompt, history, text, self.language, self.rules,
                                      source, ledger)
                cached = rank.features(self.pairs, prompt, history, text, self.language, self.rules,
                                       source, ledger, _cache=cache, _prepared=prepared)
                count = likelihood.call_count
                again = rank.features(self.pairs, prompt, history, text, self.language, self.rules,
                                      source, ledger, _cache=cache, _prepared=prepared)
                self.assertEqual(likelihood.call_count, count)
                self.assertEqual(fresh, cached)
                self.assertEqual(fresh.units, cached.units)
                self.assertEqual(cached, again)
                self.assertEqual(rank.score(self.weights, fresh), rank.score(self.weights, cached))
                self.assertEqual(rank.describe(self.weights, fresh), rank.describe(self.weights, cached))

    def fit(self, heap, prompt, draft):
        fit = Fit(draft, "draft", respond, {"teacher": self.model, "current": prompt}, ())
        fit.context.heap = heap
        return fit

    def test_heap_memo_tracks_reads_and_invalidates_changed_situations(self):
        heap = Heap()
        model_handle = heap.provide("teacher", self.model)
        prompt = Prompt("Where is the sundial?")
        heap.provide("current", prompt)
        draft = Draft("The sundial is beside the window.")
        with patch.object(rank, "features", wraps=rank.features) as measured:
            first = response_fit(self.fit(heap, prompt, draft))
            hit = self.fit(heap, prompt, draft)
            self.assertEqual(response_fit(hit), first)
            self.assertEqual(measured.call_count, 1)
            self.assertEqual(hit.context.reads, {"teacher", "current"})
            self.assertTrue(hit.context.enumerated)

            observed = replace(draft, material=draft.text)
            source_fit = self.fit(heap, prompt, observed)
            cached_source = response_fit(source_fit)
            self.assertEqual(measured.call_count, 2)
            uncached = self.fit(None, prompt, observed)
            self.assertEqual(cached_source, response_fit(uncached))

            for changed in (replace(prompt, text="Where is the prism?"),
                            replace(prompt, history=("A question", "An older answer.")),
                            replace(prompt, ledger=("A question", "An older answer."))):
                prior = measured.call_count
                actual = response_fit(self.fit(heap, changed, observed))
                self.assertEqual(measured.call_count, prior+1)
                self.assertEqual(actual, response_fit(self.fit(None, changed, observed)))

            prior = measured.call_count
            heap.update(model_handle, self.model)
            response_fit(self.fit(heap, changed, observed))
            self.assertEqual(measured.call_count, prior+1)

    def test_separate_heaps_do_not_share_cached_evidence(self):
        prompt, draft = Prompt("I collect mosaics"), Draft("Tell me about mosaics.")
        heaps = (Heap(), Heap())
        for heap in heaps:
            heap.provide("teacher", self.model)
        with patch.object(rank, "features", wraps=rank.features) as measured:
            evidence = [response_fit(self.fit(heap, prompt, draft)) for heap in heaps]
            self.assertEqual(evidence[0], evidence[1])
            self.assertEqual(measured.call_count, 2)

    def test_memoized_composition_preserves_candidates_and_scores(self):
        library = module('''
from vessel import flow
from vessel.flow import Draft
def candidate(text: str) -> Draft:
    return Draft(text)
def answer(draft: Draft) -> bytes:
    return draft.text.encode()
def compatibility(fit: Fit) -> Evidence:
    return flow.response_fit(fit)
''')
        context = {"teacher": self.model, "current": Prompt("I collect mosaics"),
                   "first": "Tell me about mosaics.", "second": "Tell me about shells."}
        cached = Composer(library, max_calls=32).explore(library.answer, context)
        with patch.object(flow, "_measurement_cache", return_value=None):
            fresh = Composer(library, max_calls=32).explore(library.answer, context)
        self.assertTrue(cached.candidates)
        self.assertEqual(sorted((candidate.value, candidate.score) for candidate in cached.candidates),
                         sorted((candidate.value, candidate.score) for candidate in fresh.candidates))


if __name__ == "__main__":
    unittest.main()
