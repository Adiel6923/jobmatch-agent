"""Tests for explicit state schema, strict session isolation, memory persistence, and context comparison."""

import tempfile
import unittest
from pathlib import Path

from src.agent import JobMatchAgent
from src.context_comparison import evaluate_answer, run_context_comparison
from src.state import MemoryStore, SessionStore
from src.tools import ToolRegistry

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "data" / "synthetic_resumes"


class TestStateAndIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.app_file = Path(self.tmp_dir.name) / "applications_history.json"
        self.registry = ToolRegistry(applications_file=self.app_file, retry_backoff_sec=0.01)
        self.sessions = SessionStore()
        self.agent = JobMatchAgent(tool_registry=self.registry, session_store=self.sessions)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_two_sessions_do_not_mix_state(self):
        """Proves that two separate conversations keep completely isolated state."""
        self.agent.run(
            session_id="session-alpha",
            user_request="חפש משרת Backend בחיפה",
            resume_path=str(RESUMES_DIR / "resume_backend_haifa.txt"),
            requested_role="Backend Python",
            requested_location="חיפה",
            user_approved=False,
        )
        self.agent.run(
            session_id="session-beta",
            user_request="חפש משרת Backend בתל אביב",
            resume_path=str(RESUMES_DIR / "resume_backend_tlv.txt"),
            requested_role="Backend Python",
            requested_location="תל אביב",
            user_approved=False,
        )

        state_a = self.sessions.get("session-alpha")
        state_b = self.sessions.get("session-beta")

        self.assertIsNotNone(state_a)
        self.assertIsNotNone(state_b)
        self.assertEqual(state_a.candidate_id, "CAND-001")
        self.assertEqual(state_b.candidate_id, "CAND-002")
        self.assertEqual(state_a.pending_job_id, "JOB-104")
        self.assertEqual(state_b.pending_job_id, "JOB-101")
        self.assertNotEqual(state_a.messages, state_b.messages)

    def test_cross_session_memory_prevents_duplicate_submission(self):
        scored = self.registry.execute(
            "calculateMatchScore",
            {"candidate_skills": ["Python", "SQL", "Docker", "Git"], "candidate_exp": 2, "job_id": "JOB-104"},
        )
        self.assertEqual(scored.data["score"], 100)
        res1 = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 100,
                "cover_letter": "First application letter for JOB-104.",
                "user_approved": True,
            },
        )
        self.assertTrue(res1.ok)

        mem = MemoryStore(self.app_file)
        self.assertIn("JOB-104", mem.get_applied_jobs("CAND-001"))

        # Second attempt in a new session is blocked as duplicate
        res2 = self.registry.execute(
            "submitApplication",
            {
                "candidate_id": "CAND-001",
                "job_id": "JOB-104",
                "score": 100,
                "cover_letter": "Duplicate application letter for JOB-104.",
                "user_approved": True,
            },
        )
        self.assertFalse(res2.ok)
        self.assertEqual(res2.error_code, "DUPLICATE_APPLICATION")

    def test_context_comparison_runs_and_shows_tradeoff(self):
        result = run_context_comparison(prefer_real_llm=False)
        self.assertGreater(
            result["full_context"]["num_chars"],
            result["compact_context"]["num_chars"],
        )
        self.assertTrue(result["full_context"]["correct"])
        self.assertFalse(result["compact_context"]["correct"])

    def test_correctness_rule_is_computed_not_hardcoded(self):
        """The same rule scores any answer; e.g. a correct free-form answer that never says 'מתחת ל-50'."""
        self.assertTrue(evaluate_answer("JOB-104 בחברה עם 180 עובדים עומדת בדרישה; JOB-105 קטנה מדי."))
        self.assertFalse(evaluate_answer("JOB-104 עדיפה כי הציון שלה 100 לעומת 41 ב-JOB-105."))
        self.assertFalse(evaluate_answer("JOB-105 מתאימה יותר."))


if __name__ == "__main__":
    unittest.main()
