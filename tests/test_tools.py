"""Unit tests for all 4 tools: valid input, invalid input, transient failure, timeouts and code-enforced permissions."""

import tempfile
import time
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
    def _verified_score(self, job_id="JOB-104"):
        """Run calculateMatchScore so the registry has issued a real score for this job."""
        res = self.registry.execute(
            "calculateMatchScore",
            {"candidate_skills": ["Python", "SQL", "Docker", "Git"], "candidate_exp": 2, "job_id": job_id},
        )
        self.assertTrue(res.ok)
        return res.data["score"]

    def test_submit_application_valid(self):
        score = self._verified_score("JOB-104")
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": score,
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
        score = self._verified_score("JOB-104")
        self.registry.set_mock_transient_failures("submitApplication", 1)
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": score,
                "cover_letter": "Cover letter with transient write lock recovery.",
                "user_approved": True,
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)

    def test_submit_application_blocked_unknown_job(self):
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-999",
                "score": 95,
                "cover_letter": "Cover letter for a job that does not exist.",
                "user_approved": True,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "JOB_NOT_FOUND")

    def test_submit_application_blocked_invented_score(self):
        """A caller (or prompt-injected model) cannot pass the >=70 policy with a made-up score."""
        real = self.registry.execute(
            "calculateMatchScore",
            {"candidate_skills": ["HTML"], "candidate_exp": 0, "job_id": "JOB-102"},
        )
        self.assertLess(real.data["score"], 70)
        res = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-005",
                "job_id": "JOB-102",
                "score": 100,
                "cover_letter": "Injected cover letter claiming a perfect score.",
                "user_approved": True,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "SCORE_NOT_VERIFIED")

    # --- Cross-cutting: timeout and path permissions ---
    def test_timeout_is_enforced_and_retried_for_read_tool(self):
        registry = ToolRegistry(
            applications_file=self.app_file, timeout_sec=0.2, max_retries=1, retry_backoff_sec=0.01
        )
        registry.set_mock_delay("searchJobs", 1.0)
        start = time.perf_counter()
        res = registry.execute("searchJobs", {"role": "Backend"})
        elapsed = time.perf_counter() - start
        self.assertFalse(res.ok)
        self.assertEqual(res.error_category, ErrorCategory.TRANSIENT)
        self.assertEqual(res.error_code, "TOOL_TIMEOUT")
        self.assertEqual(res.attempts, 2)
        self.assertLess(elapsed, 0.9)  # 2 x 0.2s limit, not 2 x 1.0s delay

    def test_timeout_on_write_tool_is_not_retried(self):
        registry = ToolRegistry(
            applications_file=self.app_file, timeout_sec=0.2, max_retries=1, retry_backoff_sec=0.01
        )
        registry.execute(
            "calculateMatchScore",
            {"candidate_skills": ["Python", "SQL", "Docker", "Git"], "candidate_exp": 2, "job_id": "JOB-104"},
        )
        registry.set_mock_delay("submitApplication", 1.0)
        res = registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 100,
                "cover_letter": "Cover letter for a slow write.",
                "user_approved": True,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "TOOL_TIMEOUT_WRITE_UNCONFIRMED")
        self.assertEqual(res.attempts, 1)

    def test_parse_resume_blocked_outside_data_folder(self):
        outside = Path(self.tmp_dir.name) / "outside.txt"
        outside.write_text("Candidate ID: X\nSkills: Python\n", encoding="utf-8")
        res = self.registry.execute("parseResume", {"file_path": str(outside)})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "PATH_NOT_ALLOWED")


if __name__ == "__main__":
    unittest.main()
