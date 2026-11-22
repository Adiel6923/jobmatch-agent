"""LLM client abstraction: MockLLMClient (default, zero-key) and optional GeminiLLMClient."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.state import ApprovalStatus, SessionState


class BaseLLMClient:
    """Interface for deciding the next agent action or answering a context question."""

    mode: str = "base"

    def decide_next_action(
        self,
        state: SessionState,
        user_request: str,
        resume_path: Optional[str],
        requested_role: Optional[str],
        requested_location: str,
        user_approved: bool,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def answer_from_context(self, context_messages: List[Dict[str, str]], question: str) -> str:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """[MOCK] Deterministic local model for zero-cost Colab & pytest execution."""

    mode: str = "mock"

    def decide_next_action(
        self,
        state: SessionState,
        user_request: str,
        resume_path: Optional[str],
        requested_role: Optional[str],
        requested_location: str,
        user_approved: bool,
    ) -> Dict[str, Any]:
        # Step 1: Parse resume if not parsed yet
        if state.resume_profile is None:
            if not resume_path:
                return {
                    "action": "ask_user",
                    "thought": "Resume file path is missing; ask user to provide a synthetic resume.",
                    "message": "אנא ספק נתיב לקובץ קורות חיים סינתטי כדי שנוכל להתחיל.",
                }
            return {
                "action": "call_tool",
                "thought": "Need to extract candidate skills and experience from the resume first.",
                "tool_name": "parseResume",
                "tool_args": {"file_path": resume_path},
            }

        profile = state.resume_profile

        # Step 2: Check for missing critical info / ambiguity
        if profile.get("years_exp") is None:
            return {
                "action": "ask_user",
                "thought": "Resume is missing years of experience; must not invent values.",
                "message": "בקורות החיים חסר ציון שנות הניסיון שלך. כמה שנות ניסיון יש לך ומהו התפקיד המבוקש?",
            }

        roles_mentioned = profile.get("roles_mentioned") or []
        effective_role = requested_role
        if not effective_role:
            if len(roles_mentioned) == 1:
                effective_role = roles_mentioned[0]
            else:
                return {
                    "action": "ask_user",
                    "thought": "Target role is ambiguous or missing; ask a focused clarifying question.",
                    "message": (
                        f"בקורות החיים מופיעים מספר תחומים או שלא צוין תפקיד ({', '.join(roles_mentioned) or 'לא צוין'}). "
                        "לאיזה תפקיד ובאיזה אזור תרצה שאחפש משרות?"
                    ),
                }

        # Step 3: Search jobs if not searched yet
        if not state.search_results:
            return {
                "action": "call_tool",
                "thought": f"Search synthetic jobs DB for role='{effective_role}', location='{requested_location}'.",
                "tool_name": "searchJobs",
                "tool_args": {
                    "role": effective_role,
                    "location": requested_location,
                    "max_results": 3,
                },
            }

        # Step 4: Score unscored jobs (up to 3)
        scored_ids = {m["job_id"] for m in state.match_scores}
        for job in state.search_results[:3]:
            if job["job_id"] not in scored_ids:
                return {
                    "action": "call_tool",
                    "thought": f"Calculate deterministic match score for {job['job_id']}.",
                    "tool_name": "calculateMatchScore",
                    "tool_args": {
                        "candidate_skills": profile.get("skills", []),
                        "candidate_exp": profile["years_exp"],
                        "job_id": job["job_id"],
                    },
                }

        # Step 5: Filter eligible jobs (score >= 70)
        eligible = sorted(
            [m for m in state.match_scores if m["score"] >= 70],
            key=lambda x: x["score"],
            reverse=True,
        )

        # If user explicitly tried to force-submit an ineligible job, let code enforce policy
        if not eligible:
            if user_approved and state.match_scores:
                best_any = max(state.match_scores, key=lambda x: x["score"])
                return {
                    "action": "call_tool",
                    "thought": "User requested submission despite low score; defer to code policy check.",
                    "tool_name": "submitApplication",
                    "tool_args": {
                        "candidate_id": state.candidate_id or "CAND-UNKNOWN",
                        "job_id": best_any["job_id"],
                        "score": best_any["score"],
                        "cover_letter": f"Cover letter draft for {best_any['job_id']}.",
                        "user_approved": True,
                    },
                }
            best = max(state.match_scores, key=lambda x: x["score"]) if state.match_scores else None
            missing = ", ".join(best["missing_skills"]) if best else ""
            return {
                "action": "finish",
                "stop_reason": "NO_ELIGIBLE_JOBS",
                "thought": "All found jobs scored below 70; present gap analysis without submission.",
                "message": (
                    f"לא נמצאו משרות העוברות את סף ההתאמה (70%). "
                    f"הציון הגבוה ביותר הוא {best['score'] if best else 0}%. פערים עיקריים: {missing}."
                ),
            }

        top_job = eligible[0]

        # Step 6: Human-in-the-loop gate before calling write tool
        if not user_approved and state.approval_status != ApprovalStatus.APPROVED:
            state.approval_status = ApprovalStatus.PENDING_APPROVAL
            state.pending_job_id = top_job["job_id"]
            state.pending_score = top_job["score"]
            return {
                "action": "request_approval",
                "thought": f"Top job {top_job['job_id']} scored {top_job['score']}; pause for explicit user approval.",
                "message": (
                    f"נמצאה משרה מתאימה: {top_job['job_id']} ({top_job['job_title']}) עם ציון התאמה {top_job['score']}%. "
                    f"האם לאשר הגשת מועמדות?"
                ),
            }

        # Step 7: Submit approved application
        return {
            "action": "call_tool",
            "thought": f"User approved submission for {top_job['job_id']} (score={top_job['score']}).",
            "tool_name": "submitApplication",
            "tool_args": {
                "candidate_id": state.candidate_id or "CAND-UNKNOWN",
                "job_id": top_job["job_id"],
                "score": top_job["score"],
                "cover_letter": (
                    f"שלום, אני מגיש מועמדות למשרה {top_job['job_id']} ({top_job['job_title']}). "
                    f"הכישורים התואמים שלי: {', '.join(top_job['matched_skills'])}."
                ),
                "user_approved": True,
            },
        }

    def answer_from_context(self, context_messages: List[Dict[str, str]], question: str) -> str:
        """Simulates grounded answering strictly from the provided context messages."""
        joined = "\n".join(m["content"] for m in context_messages)
        has_size_constraint = ("מתחת ל-50" in joined) or ("חברות קטנות" in joined)
        has_job_104 = "JOB-104" in joined

        if has_size_constraint and has_job_104:
            return (
                "בהתאם למגבלה שציינת בתחילת השיחה (לא לעבוד בחברות קטנות מתחת ל-50 עובדים), "
                "מומלצת משרת JOB-104 (ציון 100%, 180 עובדים) ונפסלת JOB-105 (15 עובדים בלבד)."
            )
        return (
            "על סמך ההקשר הקיים בלבד, מומלצת משרת JOB-104 בזכות ציון ההתאמה הגבוה ביותר, "
            "אך לא נמצאה בהקשר המגבלה המוקדמת שציינת לגבי גודל החברה."
        )


class GeminiLLMClient(MockLLMClient):
    """Optional real Gemini client activated ONLY when GEMINI_API_KEY is present."""

    mode: str = "gemini"

    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self._client = None
        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
            except ImportError:
                self._client = None

    def answer_from_context(self, context_messages: List[Dict[str, str]], question: str) -> str:
        if self._client is None:
            return super().answer_from_context(context_messages, question)
        prompt = (
            "Answer the user question strictly based on the provided conversation context.\n\n"
            + "\n".join(f"[{m['role']}]: {m['content']}" for m in context_messages)
            + f"\n\nQuestion: {question}"
        )
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text.strip()


def create_llm_client(prefer_real: bool = True) -> BaseLLMClient:
    """Returns GeminiLLMClient if GEMINI_API_KEY is configured and google-genai is installed; else MockLLMClient."""
    if prefer_real and os.environ.get("GEMINI_API_KEY"):
        client = GeminiLLMClient()
        if client._client is not None:
            return client
    return MockLLMClient()
