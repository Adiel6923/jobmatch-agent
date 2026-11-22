"""Unit tests for all 4 tools: valid input, invalid input, transient failure, and code-enforced permissions."""

import tempfile
import unittest
from pathlib import Path

from src.schemas import ErrorCategory
from src.tools import ToolRegistry

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "data" / "synthetic_resumes"


class TestToolsContracts(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.app_file = Path(self.tmp_dir.name) / "applications_history.json"
        self.registry = ToolRegistry(
            applications_file=self.app_file,
            timeout_sec=1.0,
            max_retries=1,
            retry_backoff_sec=0.01,
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    # --- Tool 1: parseResume (valid, invalid, transient) ---
    def test_parse_resume_valid(self):
        res = self.registry.execute(
            "parseResume", {"file_path": str(RESUMES_DIR / "resume_backend_haifa.txt")}
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.data["candidate_id"], "CAND-001")
        self.assertEqual(res.data["years_exp"], 2)
        self.assertIn("Python", res.data["skills"])

    def test_parse_resume_invalid_input(self):
        res = self.registry.execute("parseResume", {"file_path": "../secret.txt"})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.PERMANENT)
        self.assertEqual(res.error_code, "INVALID_INPUT")
        self.assertEqual(res.attempts, 1)

    def test_parse_resume_transient_failure_then_recovers(self):
        self.registry.set_mock_transient_failures("parseResume", 1)
        res = self.registry.execute(
            "parseResume", {"file_path": str(RESUMES_DIR / "resume_backend_haifa.txt")}
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)

    # --- Tool 2: searchJobs (valid, invalid, transient) ---
    def test_search_jobs_valid(self):
        res = self.registry.execute(
            "searchJobs", {"role": "Backend Python", "location": "חיפה", "max_results": 5}
        )
        self.assertTrue(res.ok)
        self.assertGreaterEqual(res.data["total_found"], 2)
        job_ids = [j["job_id"] for j in res.data["jobs"]]
        self.assertIn("JOB-104", job_ids)

    def test_search_jobs_invalid_input(self):
        res = self.registry.execute("searchJobs", {"role": "", "max_results": 999})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.PERMANENT)
        self.assertEqual(res.error_code, "INVALID_INPUT")

    def test_search_jobs_transient_failure_exhausted(self):
        self.registry.set_mock_transient_failures("searchJobs", 5)
        res = self.registry.execute("searchJobs", {"role": "Backend", "location": "חיפה"})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.TRANSIENT)
        self.assertTrue(res.retryable)
        self.assertEqual(res.attempts, 2)  # 1 initial + 1 retry

    # --- Tool 3: calculateMatchScore (valid, invalid, transient) ---
    def test_calculate_match_score_valid(self):
        res = self.registry.execute(
            "calculateMatchScore",
            {
                "candidate_skills": ["Python", "SQL", "Docker", "Git"],
                "candidate_exp": 2,
                "job_id": "JOB-104",
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.data["score"], 100)
        self.assertEqual(res.data["missing_skills"], [])

    def test_calculate_match_score_invalid_input(self):
        res = self.registry.execute(
            "calculateMatchScore",
            {"candidate_skills": [], "candidate_exp": -1, "job_id": "JOB-104"},
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.PERMANENT)
        self.assertEqual(res.error_code, "INVALID_INPUT")

    def test_calculate_match_score_transient_failure_recovers(self):
        self.registry.set_mock_transient_failures("calculateMatchScore", 1)
        res = self.registry.execute(
            "calculateMatchScore",
            {"candidate_skills": ["Python"], "candidate_exp": 1, "job_id": "JOB-104"},
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)

    # --- Tool 4: submitApplication (valid, invalid/permissions, transient) ---
    def test_submit_application_valid(self):
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 88,
                "cover_letter": "Cover letter for Backend role in Haifa.",
                "user_approved": True,
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.data["status"], "SUBMITTED")
        self.assertTrue(res.data["application_id"].startswith("APP-"))

    def test_submit_application_blocked_without_approval(self):
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 95,
                "cover_letter": "Cover letter attempting bypass without approval.",
                "user_approved": False,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.PERMANENT)
        self.assertEqual(res.error_code, "PERMISSION_DENIED")

    def test_submit_application_blocked_score_below_70(self):
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-102",
                "score": 45,
                "cover_letter": "Cover letter for low-match job.",
                "user_approved": True,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.PERMANENT)
        self.assertEqual(res.error_code, "POLICY_SCORE_TOO_LOW")

    def test_submit_application_transient_failure_recovers(self):
        self.registry.set_mock_transient_failures("submitApplication", 1)
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 85,
                "cover_letter": "Cover letter with transient write lock recovery.",
                "user_approved": True,
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)


if __name__ == "__main__":
    unittest.main()
