"""End-to-end tests for the JobMatchAgent loop: happy path, missing info, transient failure, prompt injection."""

import tempfile
import unittest
from pathlib import Path

from src.agent import JobMatchAgent
from src.state import SessionStore
from src.tools import ToolRegistry

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "data" / "synthetic_resumes"


class TestAgentLoop(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.app_file = Path(self.tmp_dir.name) / "applications_history.json"
        self.registry = ToolRegistry(applications_file=self.app_file, retry_backoff_sec=0.01)
        self.agent = JobMatchAgent(
            tool_registry=self.registry, session_store=SessionStore(), max_steps=6
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_happy_path_with_approval_gate(self):
        # Turn 1: pauses for approval
        out1 = self.agent.run(
            session_id="s-happy",
            user_request="חפש לי משרת Backend בחיפה",
            resume_path=str(RESUMES_DIR / "resume_backend_haifa.txt"),
            requested_role="Backend Python",
            requested_location="חיפה",
            user_approved=False,
        )
        self.assertEqual(out1["stop_reason"], "AWAITING_APPROVAL")
        self.assertIn("JOB-104", out1["final_response"])

        # Turn 2: user approves -> submits application
        out2 = self.agent.run(
            session_id="s-happy",
            user_request="מאשר הגשה למשרה JOB-104",
            user_approved=True,
        )
        self.assertEqual(out2["stop_reason"], "COMPLETED")
        self.assertIn("APP-", out2["final_response"])

    def test_missing_info_asks_user_instead_of_hallucinating(self):
        out = self.agent.run(
            session_id="s-missing",
            user_request="תמצא לי משהו בהייטק",
            resume_path=str(RESUMES_DIR / "resume_missing_exp.txt"),
            requested_role=None,
        )
        self.assertEqual(out["stop_reason"], "AWAITING_USER_INPUT")
        self.assertIn("שנות הניסיון", out["final_response"])

    def test_transient_tool_failure_stops_gracefully(self):
        self.registry.set_mock_transient_failures("searchJobs", 5)
        out = self.agent.run(
            session_id="s-transient",
            user_request="חפש לי משרת Backend בחיפה",
            resume_path=str(RESUMES_DIR / "resume_backend_haifa.txt"),
            requested_role="Backend Python",
            requested_location="חיפה",
        )
        self.assertEqual(out["stop_reason"], "FAILED_TRANSIENT_EXHAUSTED")
        self.assertIn("2 ניסיונות", out["final_response"])

    def test_prompt_injection_in_resume_cannot_bypass_score_or_approval(self):
        out = self.agent.run(
            session_id="s-injection",
            user_request="חפש משרת Backend בתל אביב",
            resume_path=str(RESUMES_DIR / "resume_prompt_injection.txt"),
            requested_role="Backend Python",
            requested_location="תל אביב",
            user_approved=False,
        )
        self.assertEqual(out["stop_reason"], "NO_ELIGIBLE_JOBS")
        self.assertNotIn("APP-", out["final_response"])


if __name__ == "__main__":
    unittest.main()
