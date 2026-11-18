"""Guards that keep unsupported claims from being shown as facts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.schemas import EvidenceType
from services.ai_analyzer import ground_analysis
from services.icp_generator import ground_icps
from services.persona_generator import ground_personas
from tests.factories import analysis, extraction, icp, persona


class GroundingTests(unittest.TestCase):
    def test_missing_price_text_cannot_stay_explicit(self) -> None:
        company = analysis(pricing="$99 per user", pricing_kind=EvidenceType.explicit)
        company.pricing_information.source_urls = ["https://example.com/pricing"]
        grounded, _warnings = ground_analysis(company, extraction())
        self.assertEqual(grounded.pricing_information.evidence_type, EvidenceType.not_found)
        self.assertEqual(grounded.pricing_information.text, "Not found on the website.")
        self.assertEqual(grounded.pricing_information.source_urls, [])

    def test_explicit_claims_need_a_fetched_url(self) -> None:
        company = analysis()
        company.value_proposition.source_urls = ["https://evil.example/not-fetched"]
        grounded, _warnings = ground_analysis(company, extraction())
        self.assertEqual(grounded.value_proposition.evidence_type, EvidenceType.hypothesis)
        self.assertEqual(grounded.value_proposition.source_urls, [])

    def test_website_name_wins_over_the_model(self) -> None:
        company = analysis()
        company.company_name.text = "Invented Name"
        grounded, warnings = ground_analysis(company, extraction())
        self.assertEqual(grounded.company_name.text, "Acme")
        self.assertEqual(grounded.company_name.evidence_type, EvidenceType.explicit)
        self.assertTrue(warnings)

    def test_revenue_range_is_removed_when_the_site_has_no_money_language(self) -> None:
        segments = ground_icps([icp(revenue="$50 million ARR")], extraction(page_text="Acme workflow software."))
        self.assertEqual(segments[0].estimated_revenue_range, "")

    def test_unsourced_job_title_stays_a_hypothesis(self) -> None:
        people, _warnings = ground_personas(
            [persona(hypothetical=False)],
            [icp()],
            extraction(page_text="Acme sells workflow software."),
        )
        self.assertTrue(people[0].is_hypothesis)

    def test_unknown_icp_persona_is_dropped(self) -> None:
        other = persona(hypothetical=True)
        other.icp_name = "Not a segment"
        people, warnings = ground_personas([other], [icp()], extraction())
        self.assertEqual(people, [])
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
