"""End-to-end unit tests covering all AI and application features with mocks."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import get_settings
from database.db import delete_analysis, get_report, list_analyses, save_report
from models.schemas import (
    AnalysisReport,
    CompanyAnalysis,
    ICPSegment,
    ICPSet,
    PersonaSet,
    PlatformProspectingFilters,
)
from services.ai_analyzer import analyze_company
from services.icp_generator import generate_icps
from services.persona_generator import generate_personas
from services.prospecting_filter_generator import generate_prospecting_filters
from services.scoring_engine import score_icps
from tests.factories import analysis as factory_analysis
from tests.factories import extraction as factory_extraction
from tests.factories import icp as factory_icp
from tests.factories import persona as factory_persona
from tests.factories import report as factory_report
from utils.validators import ValidationError, normalize_public_url


def test_url_validation():
    # Valid URLs
    assert normalize_public_url("https://example.com") == "https://example.com/"
    assert normalize_public_url("http://example.com/pricing") == "http://example.com/pricing"

    # Invalid schemas or private addresses
    with pytest.raises(ValidationError):
        normalize_public_url("ftp://example.com")

    with pytest.raises(ValidationError):
        normalize_public_url("http://localhost:8000")

    with pytest.raises(ValidationError):
        normalize_public_url("http://127.0.0.1")


def test_ai_company_analysis_pipeline(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    sample = factory_analysis()
    mock_payload = sample.model_dump(mode="json")

    with patch("services.nvidia_client.generate_response") as mock_gen:
        mock_gen.return_value = json.dumps(mock_payload)
        res, warnings = analyze_company(factory_extraction())
        assert isinstance(res, CompanyAnalysis)
        assert res.company_name.text == "Acme"


def test_icp_generation_pipeline(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    sample_icps = [factory_icp(name=f"Segment {i}") for i in range(1, 4)]
    icp_set = ICPSet(segments=sample_icps)

    with patch("services.nvidia_client.generate_response") as mock_gen:
        mock_gen.return_value = json.dumps(icp_set.model_dump(mode="json"))
        segments = generate_icps(factory_analysis(), factory_extraction())
        assert len(segments) == 3
        assert segments[0].name.startswith("Segment")


def test_persona_generation_pipeline(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    icps = [factory_icp()]
    sample_personas = [factory_persona(icp_name=icps[0].name)]
    persona_set = PersonaSet(personas=sample_personas)

    with patch("services.nvidia_client.generate_response") as mock_gen:
        mock_gen.return_value = json.dumps(persona_set.model_dump(mode="json"))
        personas, warnings = generate_personas(factory_analysis(), icps, factory_extraction())
        assert len(personas) == 1
        assert personas[0].job_title == "Controller"


def test_prospecting_filter_generation(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    filter_data = {
        "apollo_filters": ["Keywords: FinTech", "Employees: 100-500"],
        "linkedin_sales_navigator_filters": ['Title: "VP Finance" OR "Controller"'],
        "clay_filters": ["Enrich work email via Dropcontact"],
        "job_titles": ["Controller", "VP Finance"],
        "seniority": ["VP", "Director"],
        "company_size": ["100-500"],
        "industry": ["Financial Services"],
        "geography": ["North America"],
        "technology_filters": ["NetSuite", "QuickBooks"],
    }

    with patch("services.nvidia_client.generate_response") as mock_gen:
        mock_gen.return_value = json.dumps(filter_data)
        result = generate_prospecting_filters(
            factory_analysis(),
            factory_icp(),
            [factory_persona()],
        )
        assert isinstance(result, PlatformProspectingFilters)
        assert "Keywords: FinTech" in result.apollo_filters
        assert "VP Finance" in result.job_titles


def test_scoring_calculations():
    ana = factory_analysis()
    icps = [factory_icp(name="Seg A"), factory_icp(name="Seg B"), factory_icp(name="Seg C")]
    personas = [factory_persona(icp_name="Seg A")]
    ext = factory_extraction()

    scores = score_icps(ana, icps, personas, ext)
    assert len(scores) == 3
    for score in scores:
        assert 0 <= score.overall <= 100
        assert len(score.components) == 5
        for comp in score.components:
            assert 0 <= comp.score <= 100
            assert comp.reason != ""


def test_database_and_exports_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATABASE_PATH"] = str(Path(tmp) / "test.sqlite")
        rep = factory_report()
        # Save
        rep_id = save_report(rep)
        assert rep_id > 0

        # Retrieve
        loaded = get_report(rep_id)
        assert loaded is not None
        assert loaded.analysis.company_name.text == "Acme"

        # List
        items = list_analyses()
        assert len(items) == 1
        assert items[0]["id"] == rep_id

        # Delete
        deleted = delete_analysis(rep_id)
        assert deleted is True
        assert get_report(rep_id) is None
        assert len(list_analyses()) == 0

        # Export JSON & CSV validation
        json_str = rep.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        assert parsed["input_url"] == "https://example.com/"
        assert len(parsed["icps"]) == 3


def test_streamlit_ui_initial_state():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=10)
    assert not at.exception
    assert at.title[0].value == "ICP Finder"
    assert len(at.form) == 1
    assert "Company website" in at.text_input[0].label


def test_env_example_has_no_real_api_key():
    """Guard against committing a live NVIDIA key in .env.example again."""
    example = Path(__file__).resolve().parents[1] / ".env.example"
    text = example.read_text(encoding="utf-8")
    assert "NVIDIA_API_KEY=" in text
    for line in text.splitlines():
        if line.startswith("NVIDIA_API_KEY="):
            value = line.split("=", 1)[1].strip()
            assert value in {"", "nvapi-your-key-here"}
            assert len(value) < 40
