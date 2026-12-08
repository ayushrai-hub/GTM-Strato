"""Comprehensive frontend interaction tests for Streamlit application."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from database.db import save_report
from tests.factories import report as factory_report


@pytest.fixture
def app_path():
    return str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_ui_empty_state_and_sidebar(app_path):
    at = AppTest.from_file(app_path).run(timeout=10)
    assert not at.exception
    assert at.title[0].value == "ICP Finder"
    assert "What you get" in at.markdown[0].value
    assert len(at.form) == 1
    assert len(at.text_input) == 1
    assert at.text_input[0].label == "Company website"


def test_ui_invalid_url_submission(app_path, monkeypatch):
    # Form submit stays disabled until a non-placeholder key is present.
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey-for-ui")
    at = AppTest.from_file(app_path).run(timeout=10)
    at.text_input[0].input("http://127.0.0.1/admin")
    at.button[0].click().run(timeout=10)

    assert len(at.error) > 0
    message = at.error[0].value.lower()
    assert "public website" in message or "not a public" in message


def test_ui_history_open_and_delete(app_path, monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("DATABASE_PATH", str(Path(tmp) / "ui_test.sqlite"))
        rep = factory_report()
        save_report(rep)

        at = AppTest.from_file(app_path).run(timeout=10)
        assert len(at.sidebar.selectbox) == 1

        open_btn = None
        del_btn = None
        for b in at.sidebar.button:
            if b.label == "Open":
                open_btn = b
            elif b.label == "Delete":
                del_btn = b

        assert open_btn is not None
        assert del_btn is not None

        open_btn.click().run(timeout=10)
        assert not at.exception
        assert len(at.subheader) > 0
        assert at.subheader[0].value == "Acme"
        assert len(at.tabs) == 5

        del_btn.click().run(timeout=10)
        assert not at.exception
