"""Visible rank-only teaching controls over decoded native-value operations."""
import json
import unittest

from vessel import curriculum, formatlearn, induce, language, rank
from vessel.model import Pair
from vessel.tests.test_formatlearn import FIRST, SECOND, teaching, write


class NativePreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = (Pair("Where is the compass?", "The compass rests on the oak shelf."),
                     Pair("Where is the kettle?", "The kettle rests by the stone basin."),
                     Pair("Hello there", "Hello. It is good to see you."),
                     Pair("Hi, are you around?", "Hello. I'm here."))
        cls.language = language.fit(cls.pairs, epochs=5)
        cls.rules = induce.fit(cls.pairs)

    def test_native_projection_exercises_preserve_source_values_and_provenance(self):
        formats = teaching(FIRST)
        rows = curriculum.native_projections(formats, self.pairs, budget=20)
        self.assertEqual(rows, curriculum.native_projections(formats, self.pairs, budget=20))
        self.assertTrue(rows)
        self.assertLessEqual(len(rows), 20)
        for row in rows:
            example = formats[row.source_index]
            value = example.value
            for key in row.path:
                value = value[int(key)] if isinstance(value, list) else value[key]
            self.assertEqual(row.candidate, ".".join(row.path)+": "+str(value))
            self.assertEqual(row.source, example.source)
            self.assertEqual(row.collection, "supplied format-teaching sequence")

    def test_shallow_metadata_teaches_unseen_nested_field_selection_across_conventions(self):
        for convention in (FIRST, SECOND):
            audit = []
            weights = rank.fit(self.pairs, self.language, self.rules, formats=teaching(convention), audit=audit)
            for value, path, query in (({"atrium": {"reading": "ochre", "duration": 61}, "open": True},
                                       "atrium.reading", "What is the atrium reading?"),
                                      ({"archive": {"shelf": 23, "owner": "maren"}, "active": False},
                                       "archive.shelf", "Which shelf belongs to the archive?"),
                                      ({"station": {"ready": False, "slot": 31}, "label": "north"},
                                       "station.ready", "Is the station ready?")):
                with self.subTest(convention=convention, query=query):
                    source = write(value, convention)
                    first, second = path.split(".")
                    correct = path+": "+str(value[first][second])
                    other = next(key for key in value[first] if key != second)
                    wrong = first+"."+other+": "+str(value[first][other])
                    def score(text):
                        return rank.score(weights, rank.features(self.pairs, query, (), text,
                                                                 self.language, self.rules, source))
                    for negative in (source, str(value), wrong,
                                     source+" "+self.pairs[0].assistant,
                                     correct+" "+self.pairs[0].assistant):
                        self.assertGreater(score(correct), score(negative), negative)
            self.assertTrue(any(row["collection"] == "supplied format-teaching sequence" for row in audit))

    def test_boundary_correspondences_transfer_and_reverse_with_teaching(self):
        pairs = (Pair("Tovin inspect quartz", "Round token."), Pair("Inspect quartz tovin", "Square token."),
                 Pair("Tovin inspect slate", "Round token."), Pair("Inspect slate tovin", "Square token."))
        changed = tuple(Pair(pair.user, "Square token." if pair.assistant == "Round token." else "Round token.") for pair in pairs)
        for lessons, expected, wrong in ((pairs, "Round token.", "Square token."),
                                         (changed, "Square token.", "Round token.")):
            weights = rank.fit(lessons)
            query = "Tovin, inspect a newly found mineral and compare the shape in good light please"
            self.assertGreater(rank.score(weights, rank.features(lessons, query, (), expected)),
                               rank.score(weights, rank.features(lessons, query, (), wrong)))

    def test_input_boundary_evidence_survives_tail_growth_without_restarting_inside_a_reply(self):
        short = rank.features(self.pairs, "Tovin inspect", (), "A first sentence. A second sentence.")
        long = rank.features(self.pairs, "Tovin inspect many new details and compare the available shapes", (),
                             "A first sentence. A second sentence.")
        first = {key: value for key, value in short.items() if key.startswith("boundary_current/first1:")}
        self.assertTrue(first)
        self.assertEqual(first, {key: value for key, value in long.items() if key.startswith("boundary_current/first1:")})
        self.assertFalse(any(key.startswith("boundary_") for _, unit in long.units for key in unit))


if __name__ == "__main__":
    unittest.main()
