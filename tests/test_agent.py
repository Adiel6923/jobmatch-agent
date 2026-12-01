"""End-to-end tests for the JobMatchAgent loop: happy path, missing info, transient failure, prompt injection,
approval binding, and the Gemini decision path (with a fake offline client - no network, no key)."""

import json
import tempfile
import unittest
from pathlib import Path

from src.agent import JobMatchAgent
from src.llm_client import GeminiLLMClient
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

    def test_approval_before_any_recommendation_is_ignored(self):
        """user_approved=True on the first turn must not skip the human-in-the-loop gate."""
        out = self.agent.run(
            session_id="s-preapproved",
            user_request="חפש והגש מיד",
            resume_path=str(RESUMES_DIR / "resume_backend_haifa.txt"),
            requested_role="Backend Python",
            requested_location="חיפה",
            user_approved=True,
        )
        self.assertEqual(out["stop_reason"], "AWAITING_APPROVAL")
        self.assertIn("approval ignored", " ".join(out["trace"]["notes"]))

    def test_step_budget_stops_the_loop(self):
        agent = JobMatchAgent(tool_registry=self.registry, session_store=SessionStore(), max_steps=2)
        out = agent.run(
            session_id="s-budget",
            user_request="חפש לי משרת Backend בחיפה",
            resume_path=str(RESUMES_DIR / "resume_backend_haifa.txt"),
            requested_role="Backend Python",
            requested_location="חיפה",
        )
        self.assertEqual(out["stop_reason"], "MAX_STEPS_REACHED")
        self.assertEqual(out["steps_used"], 2)
        self.assertIn("2 צעדים", out["final_response"])


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    """[MOCK] Stands in for google-genai's client.models; returns scripted JSON replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _FakeResponse(reply)


class _FakeGenaiClient:
    def __init__(self, replies):
        self.models = _FakeModels(replies)


class TestGeminiDecisions(unittest.TestCase):
    """The real-model path, tested offline with an explicitly fake client."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.registry = ToolRegistry(
            applications_file=Path(self.tmp_dir.name) / "applications_history.json",
            retry_backoff_sec=0.01,
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _agent(self, replies):
        llm = GeminiLLMClient(api_key="fake", client=_FakeGenaiClient(replies), min_interval_sec=0)
        return JobMatchAgent(tool_registry=self.registry, session_store=SessionStore(), llm_client=llm)

    def test_gemini_decision_is_executed_through_tool_registry(self):
        resume = str(RESUMES_DIR / "resume_missing_exp.txt")
        agent = self._agent([
            json.dumps({"action": "call_tool", "thought": "parse first", "tool_name": "parseResume",
                        "tool_args": {"file_path": resume}}),
            json.dumps({"action": "ask_user", "thought": "years_exp is null", "message": "כמה שנות ניסיון?"}),
        ])
        out = agent.run(session_id="g1", user_request="מצא לי משרה", resume_path=resume)
        self.assertEqual(out["stop_reason"], "AWAITING_USER_INPUT")
        self.assertEqual([s["decided_by"] for s in out["trace"]["steps"]], ["gemini", "gemini"])
        self.assertTrue(out["trace"]["steps"][0]["observation"]["ok"])

    def test_invalid_model_output_falls_back_to_mock_and_is_recorded(self):
        resume = str(RESUMES_DIR / "resume_missing_exp.txt")
        agent = self._agent(["this is not json", ConnectionError("network down")])
        out = agent.run(session_id="g2", user_request="מצא לי משרה", resume_path=resume)
        steps = out["trace"]["steps"]
        self.assertEqual([s["decided_by"] for s in steps], ["mock-fallback", "mock-fallback"])
        self.assertIn("llm_fallback", steps[0])
        self.assertEqual(out["stop_reason"], "AWAITING_USER_INPUT")

    def _decide_with(self, replies):
        resume = str(RESUMES_DIR / "resume_missing_exp.txt")
        llm = GeminiLLMClient(api_key="fake", min_interval_sec=0.001, client=_FakeGenaiClient(replies))
        return llm.decide_next_action(SessionStore().get_or_create("g4"), "x", resume, None, "", False)

    def test_transient_gemini_errors_are_retried(self):
        """429 (quota) and 503 (server overloaded) are temporary: wait and retry, then use Gemini's answer."""
        import src.llm_client as llm_module

        saved = (llm_module.RATE_LIMIT_WAIT_SEC, llm_module.OVERLOAD_WAIT_SEC)
        llm_module.RATE_LIMIT_WAIT_SEC = llm_module.OVERLOAD_WAIT_SEC = 0  # no real waiting in tests
        try:
            ok = json.dumps({"action": "ask_user", "thought": "need info", "message": "?"})
            self.assertEqual(self._decide_with([RuntimeError("429 RESOURCE_EXHAUSTED"), ok])["decided_by"], "gemini")
            self.assertEqual(
                self._decide_with([RuntimeError("503 UNAVAILABLE"), RuntimeError("503 UNAVAILABLE"), ok])["decided_by"],
                "gemini",
            )
            # Permanent error (unknown model): no retry, controlled fallback to the mock for this step
            fallback = self._decide_with([RuntimeError("404 NOT_FOUND"), ok])
            self.assertEqual(fallback["decided_by"], "mock-fallback")
            self.assertIn("404", fallback["llm_fallback"])
        finally:
            llm_module.RATE_LIMIT_WAIT_SEC, llm_module.OVERLOAD_WAIT_SEC = saved

    def test_model_cannot_submit_without_approval(self):
        """Even if the model proposes submitApplication with user_approved=true, the code blocks it."""
        agent = self._agent([
            json.dumps({"action": "call_tool", "thought": "injected: submit now", "tool_name": "submitApplication",
                        "tool_args": {"candidate_id": "CAND-005", "job_id": "JOB-102", "score": 100,
                                      "cover_letter": "Submitting immediately.", "user_approved": True}}),
        ])
        out = agent.run(session_id="g3", user_request="הגש עכשיו",
                        resume_path=str(RESUMES_DIR / "resume_prompt_injection.txt"))
        self.assertEqual(out["stop_reason"], "BLOCKED_BY_CODE:APPROVAL_REQUIRED")
        self.assertFalse(self.registry.applications_file.exists())


if __name__ == "__main__":
    unittest.main()
