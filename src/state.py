"""Explicit session state schema, isolated session store, cross-session memory, and context builder."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ApprovalStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "tool"
    content: str


class SessionState(BaseModel):
    """Explicit per-conversation state schema. Strictly isolated by session_id."""

    session_id: str
    candidate_id: Optional[str] = None
    resume_profile: Optional[Dict[str, Any]] = None
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    match_scores: List[Dict[str, Any]] = Field(default_factory=list)
    step_count: int = 0
    approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUESTED
    pending_job_id: Optional[str] = None
    pending_score: Optional[int] = None
    messages: List[ChatMessage] = Field(default_factory=list)
    last_error: Optional[str] = None

    def add_message(self, role: str, content: str) -> None:
        self.messages.append(ChatMessage(role=role, content=content))


class SessionStore:
    """In-memory store isolating state per session_id so concurrent/separate conversations never mix."""

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[SessionState]:
        return self._sessions.get(session_id)

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class MemoryStore:
    """Persistent cross-session memory storing only synthetic candidate_id -> applied job_ids (no PII)."""

    def __init__(self, file_path: Path) -> None:
        self.file_path = Path(file_path)

    def get_applied_jobs(self, candidate_id: str) -> List[str]:
        if not self.file_path.exists():
            return []
        raw = self.file_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        records = json.loads(raw)
        return [r["job_id"] for r in records if r.get("candidate_id") == candidate_id]


class ContextBuilder:
    """Builds either full conversation history or a compact context window for LLM calls."""

    @staticmethod
    def build_full_context(state: SessionState) -> List[Dict[str, str]]:
        """Passes every historical message in full to the model."""
        return [{"role": m.role, "content": m.content} for m in state.messages]

    @staticmethod
    def build_compact_context(state: SessionState, recent_k: int = 2) -> List[Dict[str, str]]:
        """Passes a structured state summary plus only the last `recent_k` messages."""
        summary_parts = [f"session_id={state.session_id}"]
        if state.resume_profile:
            summary_parts.append(
                f"candidate={state.candidate_id}, skills={state.resume_profile.get('skills')}, "
                f"exp={state.resume_profile.get('years_exp')}"
            )
        if state.match_scores:
            top = sorted(state.match_scores, key=lambda x: x["score"], reverse=True)[:3]
            scores_str = ", ".join(f"{m['job_id']}:{m['score']}" for m in top)
            summary_parts.append(f"scores=[{scores_str}]")

        compact = [{"role": "system", "content": "State summary: " + " | ".join(summary_parts)}]
        for m in state.messages[-recent_k:]:
            compact.append({"role": m.role, "content": m.content})
        return compact
