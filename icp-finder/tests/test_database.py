"""SQLite history round trip."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.db import get_report, list_analyses, save_report
from tests.factories import report


class DatabaseTests(unittest.TestCase):
    def test_save_list_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DATABASE_PATH"] = str(Path(tmp) / "icp.sqlite")
            saved = report()
            analysis_id = save_report(saved)
            rows = list_analyses()
            self.assertEqual(rows[0]["id"], analysis_id)
            self.assertEqual(rows[0]["company_name"], "Acme")
            loaded = get_report(analysis_id)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.analysis.company_name.text, "Acme")
            self.assertEqual(len(loaded.icps), 3)
            self.assertEqual(len(loaded.scores), 3)
            self.assertIsNone(get_report(9999))


if __name__ == "__main__":
    unittest.main()
