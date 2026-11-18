"""The local score stays inside 0-100 and prefers supported segments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.scoring_engine import WEIGHTS, score_icps
from tests.factories import analysis, extraction, icp, persona


class ScoringTests(unittest.TestCase):
    def test_weights_sum_to_one_and_scores_are_bounded(self) -> None:
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
        extracted = extraction()
        company = analysis()
        segments = [icp(), icp("Thin segment", confidence=10, revenue="")]
        segments[1].evidence = []
        segments[1].core_business_problems = []
        segments[1].prospecting_filters = []
        segments[1].buying_triggers = []
        people = [persona(segments[0].name)]
        scores = score_icps(company, segments, people, extracted)
        self.assertEqual(scores[0].icp_name, "Mid-market finance teams")
        for score in scores:
            self.assertGreaterEqual(score.overall, 0)
            self.assertLessEqual(score.overall, 100)
            for component in score.components:
                self.assertGreaterEqual(component.score, 0)
                self.assertLessEqual(component.score, 100)
                self.assertTrue(component.reason)

    def test_trigger_reason_calls_itself_a_hypothesis(self) -> None:
        scores = score_icps(analysis(), [icp()], [persona()], extraction())
        trigger = next(component for component in scores[0].components if component.name == "Buying triggers")
        self.assertIn("hypotheses", trigger.reason.lower())


if __name__ == "__main__":
    unittest.main()
