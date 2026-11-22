"""JobMatch Agent: controlled ReAct loop with step budget, state isolation, and trace logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.llm_client import BaseLLMClient, MockLLMClient
from src.schemas import ErrorCategory
from src.state import ApprovalStatus, MemoryStore, SessionStore
from src.tools import ToolRegistry


class JobMatchAgent:
    """Single-agent ReAct loop with explicit stop conditions and trace recording."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        session_store: Optional[SessionStore] = None,
        llm_client: Optional[BaseLLMClient] = None,
        max_steps: int = 6,
    ):
        self.tools = tool_registry or ToolRegistry()
        self.sessions = session_store or SessionStore()
        self.memory = MemoryStore(self.tools.applications_file)
        self.llm = llm_client or MockLLMClient()
        self.max_steps = max_steps

    def run(
        self,
        session_id: str,
        user_request: str,
        resume_path: Optional[str] = None,
        requested_role: Optional[str] = None,
        requested_location: str = "",
        user_approved: bool = False,
        trace_output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        state = self.sessions.get_or_create(session_id)
        state.add_message("user", user_request)
        if user_approved:
            state.approval_status = ApprovalStatus.APPROVED

        trace: Dict[str, Any] = {
            "session_id": session_id,
            "llm_mode": self.llm.mode,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "max_steps": self.max_steps,
            "user_request": user_request,
            "steps": [],
            "stop_reason": None,
            "final_response": None,
        }

        final_message = ""
        stop_reason = "MAX_STEPS_REACHED"

        for _ in range(self.max_steps):
            if state.step_count >= self.max_steps:
                stop_reason = "MAX_STEPS_REACHED"
                final_message = "הסוכן הגיע לתקציב הצעדים המקסימלי (6 צעדים) ועצר בצורה מבוקרת."
                break

            decision = self.llm.decide_next_action(
                state=state,
                user_request=user_request,
                resume_path=resume_path,
                requested_role=requested_role,
                requested_location=requested_location,
                user_approved=user_approved,
            )
            action = decision["action"]

            if action == "ask_user":
                stop_reason = "AWAITING_USER_INPUT"
                final_message = decision["message"]
                trace["steps"].append({
                    "step": state.step_count + 1,
                    "actor": "model",
                    "thought": decision["thought"],
                    "action": "ask_user",
                    "observation": None,
                })
                break

            if action == "request_approval":
                stop_reason = "AWAITING_APPROVAL"
                final_message = decision["message"]
                trace["steps"].append({
                    "step": state.step_count + 1,
                    "actor": "model+code",
                    "thought": decision["thought"],
                    "action": "request_approval",
                    "observation": {
                        "pending_job_id": state.pending_job_id,
                        "pending_score": state.pending_score,
                    },
                })
                break

            if action == "finish":
                stop_reason = decision.get("stop_reason", "COMPLETED")
                final_message = decision["message"]
                trace["steps"].append({
                    "step": state.step_count + 1,
                    "actor": "model",
                    "thought": decision["thought"],
                    "action": "finish",
                    "observation": None,
                })
                break

            if action == "call_tool":
                state.step_count += 1
                tool_name = decision["tool_name"]
                tool_args = decision["tool_args"]
                result = self.tools.execute(tool_name, tool_args)

                trace["steps"].append({
                    "step": state.step_count,
                    "actor": "model->code",
                    "thought": decision["thought"],
                    "action": f"call_tool:{tool_name}",
                    "tool_args": tool_args,
                    "observation": result.model_dump(),
                })
                state.add_message("tool", f"{tool_name} -> ok={result.ok}")

                if not result.ok:
                    state.last_error = f"{result.error_code}: {result.error_message}"
                    if result.error_category == ErrorCategory.TRANSIENT:
                        stop_reason = "FAILED_TRANSIENT_EXHAUSTED"
                        final_message = (
                            f"אירעה שגיאה זמנית בהפעלת הכלי {tool_name} "
                            f"(לאחר {result.attempts} ניסיונות): {result.error_message}. "
                            "הפרופיל שלך נשמר במצב השיחה, אנא נסה שוב מאוחר יותר."
                        )
                    else:
                        stop_reason = f"BLOCKED_OR_FAILED:{result.error_code}"
                        final_message = (
                            f"הפעולה נחסמה או נכשלה ({result.error_code}): {result.error_message}"
                        )
                    break

                # Update explicit session state from successful observation
                assert result.data is not None
                if tool_name == "parseResume":
                    state.resume_profile = result.data
                    state.candidate_id = result.data.get("candidate_id")
                elif tool_name == "searchJobs":
                    state.search_results = result.data.get("jobs", [])
                    if not state.search_results:
                        stop_reason = "NO_JOBS_FOUND"
                        final_message = "לא נמצאו משרות תואמות במאגר עבור הקריטריונים שהוזנו."
                        break
                elif tool_name == "calculateMatchScore":
                    state.match_scores.append(result.data)
                elif tool_name == "submitApplication":
                    stop_reason = "COMPLETED"
                    final_message = (
                        f"המועמדות למשרה {result.data['job_id']} נרשמה בהצלחה "
                        f"(אסמכתא: {result.data['application_id']}, ציון התאמה: {result.data['score']}%)."
                    )
                    break

        state.add_message("assistant", final_message)
        trace["stop_reason"] = stop_reason
        trace["final_response"] = final_message
        trace["total_steps_used"] = state.step_count

        if trace_output_path is not None:
            trace_output_path = Path(trace_output_path)
            trace_output_path.parent.mkdir(parents=True, exist_ok=True)
            trace_output_path.write_text(
                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        return {
            "session_id": session_id,
            "stop_reason": stop_reason,
            "final_response": final_message,
            "steps_used": state.step_count,
            "trace": trace,
        }
