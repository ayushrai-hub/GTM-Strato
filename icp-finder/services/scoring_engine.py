"""Explainable ICP scores. The numbers come from the extracted evidence, not another model call."""

from __future__ import annotations

import re

from models.schemas import (
    BuyerPersona,
    CompanyAnalysis,
    EvidenceType,
    ICPScore,
    ICPSegment,
    RoleType,
    ScoreComponent,
    WebsiteExtraction,
    profile_fields,
)

WEIGHTS = {
    "Evidence": 0.30,
    "Problem fit": 0.25,
    "Buying triggers": 0.15,
    "Reachability": 0.15,
    "Commercial clarity": 0.15,
}

_STOPWORDS = {
    "about",
    "after",
    "their",
    "there",
    "these",
    "those",
    "where",
    "which",
    "while",
    "would",
    "could",
    "should",
    "company",
    "customer",
    "customers",
    "business",
    "product",
    "service",
}


def _clamp(value: float) -> int:
    return max(0, min(100, int(round(value))))


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z]{5,}", text.lower())
        if token not in _STOPWORDS
    ]


def _hits(items: list[str], blob: str) -> int:
    hits = 0
    for item in items:
        tokens = _tokens(item)
        if tokens and any(token in blob for token in tokens):
            hits += 1
    return hits


def _stated(value: str) -> bool:
    text = value.strip().lower()
    return bool(text) and "not stated" not in text and "not found" not in text


def _component(name: str, score: int, reason: str) -> ScoreComponent:
    return ScoreComponent(name=name, score=_clamp(score), weight=WEIGHTS[name], reason=reason)


def _evidence(icp: ICPSegment, analysis: CompanyAnalysis) -> ScoreComponent:
    fields = [field for _label, field in profile_fields(analysis)]
    explicit = sum(1 for field in fields if field.evidence_type == EvidenceType.explicit)
    coverage = explicit / len(fields)
    score = 0.5 * _clamp(icp.confidence_score) + 0.5 * coverage * 100
    extra_assumptions = max(0, len(icp.assumptions) - len(icp.evidence))
    score -= extra_assumptions * 8
    if not icp.evidence:
        score -= 15
    reason = (
        f"{explicit} of {len(fields)} company fields are explicit website facts. "
        f"Model confidence is {_clamp(icp.confidence_score)}. "
        f"This segment has {len(icp.evidence)} supporting notes and {len(icp.assumptions)} assumptions."
    )
    return _component("Evidence", score, reason)


def _problem_fit(icp: ICPSegment, analysis: CompanyAnalysis, extraction: WebsiteExtraction) -> ScoreComponent:
    blob = " ".join(analysis.potential_customer_problems.items).lower()
    blob += " " + " ".join(page.text.lower() for page in extraction.pages)
    problem_hits = _hits(icp.core_business_problems, blob)
    reason_hits = _hits(icp.reasons_to_buy, blob)
    score = 20 + problem_hits * 15 + reason_hits * 10 + min(20, len(icp.core_business_problems) * 5)
    if problem_hits == 0:
        score = min(score, 40)
    reason = (
        f"{problem_hits} of {len(icp.core_business_problems)} problems overlap the website or the stated pains. "
        f"{reason_hits} reasons to buy use that same vocabulary."
    )
    return _component("Problem fit", score, reason)


def _triggers(icp: ICPSegment) -> ScoreComponent:
    specific = [item for item in icp.buying_triggers if len(item) >= 20]
    score = 15 + len(specific) * 18 + len(icp.buying_triggers) * 4
    reason = (
        f"{len(icp.buying_triggers)} buying triggers were proposed, {len(specific)} of them specific. "
        "Triggers are planning hypotheses, not observed buying intent."
    )
    return _component("Buying triggers", score, reason)


def _reachability(icp: ICPSegment, personas: list[BuyerPersona]) -> ScoreComponent:
    mine = [persona for persona in personas if persona.icp_name == icp.name]
    decision_makers = [persona for persona in mine if persona.role_type == RoleType.decision_maker]
    score = 15
    score += min(25, len(icp.prospecting_filters) * 8)
    if _stated(icp.employee_range):
        score += 15
    if any(_stated(market) for market in icp.geographic_markets):
        score += 10
    if decision_makers:
        score += 20
    hypothetical = sum(1 for persona in mine if persona.is_hypothesis)
    if mine and hypothetical == len(mine):
        score -= 10
    reason = (
        f"{len(icp.prospecting_filters)} prospecting filters and {len(decision_makers)} decision-maker roles. "
        f"{hypothetical} of {len(mine)} personas are still hypotheses."
    )
    return _component("Reachability", score, reason)


def _commercial(icp: ICPSegment, analysis: CompanyAnalysis) -> ScoreComponent:
    score = 25
    pricing = analysis.pricing_information.evidence_type
    if pricing == EvidenceType.explicit:
        score += 30
        pricing_note = "Pricing text was found on the website."
    elif pricing == EvidenceType.hypothesis:
        score += 10
        pricing_note = "Pricing is only a hypothesis."
    else:
        pricing_note = "Pricing was not found, so commercial clarity stays limited."
    if _stated(icp.company_size):
        score += 20
    if _stated(icp.estimated_revenue_range):
        score += 15
    reason = (
        f"{pricing_note} Company size is {'stated' if _stated(icp.company_size) else 'not stated'}. "
        f"Revenue range is {'supported' if _stated(icp.estimated_revenue_range) else 'not supported'}."
    )
    return _component("Commercial clarity", score, reason)


def score_icps(
    analysis: CompanyAnalysis,
    icps: list[ICPSegment],
    personas: list[BuyerPersona],
    extraction: WebsiteExtraction,
) -> list[ICPScore]:
    """Rank segments with a fixed rubric a GTM team can audit."""
    scores: list[ICPScore] = []
    for icp in icps:
        components = [
            _evidence(icp, analysis),
            _problem_fit(icp, analysis, extraction),
            _triggers(icp),
            _reachability(icp, personas),
            _commercial(icp, analysis),
        ]
        overall = _clamp(sum(component.score * component.weight for component in components))
        strongest = max(components, key=lambda component: component.score)
        weakest = min(components, key=lambda component: component.score)
        scores.append(
            ICPScore(
                icp_name=icp.name,
                overall=overall,
                components=components,
                summary=(
                    f"{icp.name} scores {overall}. "
                    f"Strongest input: {strongest.name} ({strongest.score}). "
                    f"Weakest input: {weakest.name} ({weakest.score})."
                ),
            )
        )
    scores.sort(key=lambda score: score.overall, reverse=True)
    return scores
