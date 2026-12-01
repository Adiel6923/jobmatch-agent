"""JobMatch Agent: controlled ReAct loop with step budget, state isolation, and trace logging.

The model proposes each action; the code here decides whether it may run:
    * approval is valid only as an answer to a pending approval request, and only for that job;
    * submitApplication arguments must match the session state (candidate, approved job, computed score);
    * every tool call goes through ToolRegistry.execute (schema, permissions, timeout, retry);
    * the loop stops on a terminal action, on a failed tool call, or when the step budget is used up.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.llm_client import MIN_ELIGIBLE_SCORE, BaseLLMClient, MockLLMClient
from src.schemas import ErrorCategory
from src.state import ApprovalStatus, MemoryStore, SessionState, SessionStore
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

    # --- code-side guards -------------------------------------------------
    @staticmethod
    def _choose_pending_job(state: SessionState, proposed_job_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """Pick the job to ask approval for: the model's choice if it is eligible, else the best eligible job."""
        eligible = [m for m in state.match_scores if m["score"] >= MIN_ELIGIBLE_SCORE]
        if not eligible:
            return None
        chosen = next((m for m in eligible if m["job_id"] == proposed_job_id), None)
        return chosen or max(eligible, key=lambda m: m["score"])

    @staticmethod
    def _guard_submission(state: SessionState, args: Dict[str, Any]) -> Optional[str]:
        """Return an error code if the proposed submitApplication call does not match the state."""
        if state.approval_status != ApprovalStatus.APPROVED or not state.pending_job_id:
            return "APPROVAL_REQUIRED"
        if args.get("job_id") != state.pending_job_id:
            return "JOB_NOT_APPROVED"
        if args.get("candidate_id") != state.candidate_id:
            return "CANDIDATE_MISMATCH"
        computed = next((m["score"] for m in state.match_scores if m["job_id"] == args.get("job_id")), None)
        if computed is None or args.get("score") != computed:
            return "SCORE_MISMATCH"
        return None

    # --- main loop --------------------------------------------------------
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

        trace: Dict[str, Any] = {
            "session_id": session_id,
            "llm_mode": self.llm.mode,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "max_steps": self.max_steps,
            "user_request": user_request,
            "user_approved_input": user_approved,
            "notes": [],
            "steps": [],
            "stop_reason": None,
            "final_response": None,
        }

        # Approval counts only as an answer to a pending approval request (bound to that job).
        if user_approved:
            if state.approval_status == ApprovalStatus.PENDING_APPROVAL and state.pending_job_id:
                state.approval_status = ApprovalStatus.APPROVED
                trace["notes"].append(f"code: user approved pending job {state.pending_job_id}")
            else:
                trace["notes"].append("code: approval ignored - there was no pending approval request")

        final_message = ""
        stop_reason = "MAX_STEPS_REACHED"
        steps: List[Dict[str, Any]] = trace["steps"]
        run_steps = 0  # tool calls in THIS run; the budget is per run (state.step_count is per session)

        while True:
            if run_steps >= self.max_steps:
                stop_reason = "MAX_STEPS_REACHED"
                final_message = (
                    f"הסוכן הגיע לתקציב הצעדים המקסימלי ({self.max_steps} צעדים) ועצר בצורה מבוקרת."
                )
                break

            decision = self.llm.decide_next_action(
                state=state,
                user_request=user_request,
                resume_path=resume_path,
                requested_role=requested_role,
                requested_location=requested_location,
                user_approved=state.approval_status == ApprovalStatus.APPROVED,
            )
            action = decision.get("action")
            step_record: Dict[str, Any] = {
                "step": run_steps + 1,
                "decided_by": decision.get("decided_by", self.llm.mode),
                "thought": decision.get("thought", ""),
            }
            if decision.get("llm_fallback"):
                step_record["llm_fallback"] = decision["llm_fallback"]

            if action == "ask_user":
                stop_reason = "AWAITING_USER_INPUT"
                final_message = decision.get("message", "")
                steps.append({**step_record, "actor": "model", "action": "ask_user", "observation": None})
                break

            if action == "request_approval":
                job = self._choose_pending_job(state, decision.get("job_id"))
                if job is None:
                    stop_reason = "NO_ELIGIBLE_JOBS"
                    final_message = "לא נמצאו משרות העוברות את סף ההתאמה (70%), ולכן לא תוגש מועמדות."
                    steps.append({**step_record, "actor": "code", "action": "finish",
                                  "observation": {"reason": "approval requested but no job scored >= 70"}})
                    break
                state.approval_status = ApprovalStatus.PENDING_APPROVAL
                state.pending_job_id = job["job_id"]
                state.pending_score = job["score"]
                stop_reason = "AWAITING_APPROVAL"
                final_message = decision.get("message") or (
                    f"נמצאה משרה מתאימה: {job['job_id']} עם ציון התאמה {job['score']}%. האם לאשר הגשת מועמדות?"
                )
                steps.append({**step_record, "actor": "model+code", "action": "request_approval",
                              "observation": {"pending_job_id": state.pending_job_id,
                                              "pending_score": state.pending_score}})
                break

            if action == "finish":
                stop_reason = decision.get("stop_reason", "COMPLETED")
                final_message = decision.get("message", "")
                steps.append({**step_record, "actor": "model", "action": "finish", "observation": None})
                break

            if action != "call_tool":
                stop_reason = "INVALID_MODEL_ACTION"
                final_message = "המודל החזיר פעולה לא מוכרת, והסוכן עצר בצורה מבוקרת."
                steps.append({**step_record, "actor": "code", "action": f"rejected:{action}", "observation": None})
                break

            tool_name = decision["tool_name"]
            tool_args = dict(decision["tool_args"])

            # Code guard before the write tool: the model cannot approve or change the target on its own.
            if tool_name == "submitApplication":
                blocked = self._guard_submission(state, tool_args)
                if blocked:
                    stop_reason = f"BLOCKED_BY_CODE:{blocked}"
                    final_message = f"הגשת המועמדות נחסמה בקוד ({blocked}) לפני הפעלת הכלי."
                    steps.append({**step_record, "actor": "code", "action": "blocked:submitApplication",
                                  "tool_args": tool_args, "observation": {"error_code": blocked}})
                    break
                tool_args["user_approved"] = True  # set by code after the guard, never taken from the model

            # The model only chooses WHICH job to score; the candidate facts come from the parsed resume.
            if tool_name == "calculateMatchScore" and state.resume_profile:
                facts = {
                    "candidate_skills": state.resume_profile.get("skills", []),
                    "candidate_exp": state.resume_profile.get("years_exp"),
                }
                if any(tool_args.get(k) != v for k, v in facts.items()):
                    step_record["args_corrected_by_code"] = {k: tool_args.get(k) for k in facts}
                    tool_args.update(facts)

            run_steps += 1
            state.step_count += 1
            result = self.tools.execute(tool_name, tool_args)
            observation = result.model_dump()
            steps.append({**step_record, "actor": "model->code",
                          "action": f"call_tool:{tool_name}", "tool_args": tool_args,
                          "observation": observation})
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

            # Update explicit session state from the successful observation
            assert result.data is not None
            if tool_name == "parseResume":
                state.resume_profile = result.data
                state.candidate_id = result.data.get("candidate_id")
                if result.data.get("injection_detected"):
                    trace["notes"].append(
                        "code: resume text contains instruction-like content; it is treated as data only"
                    )
            elif tool_name == "searchJobs":
                state.search_results = result.data.get("jobs", [])
                if not state.search_results:
                    stop_reason = "NO_JOBS_FOUND"
                    final_message = "לא נמצאו משרות תואמות במאגר עבור הקריטריונים שהוזנו."
                    break
            elif tool_name == "calculateMatchScore":
                state.match_scores = [m for m in state.match_scores if m["job_id"] != result.data["job_id"]]
                state.match_scores.append(result.data)
            elif tool_name == "submitApplication":
                state.approval_status = ApprovalStatus.NOT_REQUESTED
                state.pending_job_id = None
                state.pending_score = None
                stop_reason = "COMPLETED"
                final_message = (
                    f"המועמדות למשרה {result.data['job_id']} נרשמה בהצלחה "
                    f"(אסמכתא: {result.data['application_id']}, ציון התאמה: {result.data['score']}%)."
                )
                break

        state.add_message("assistant", final_message)
        trace["stop_reason"] = stop_reason
        trace["final_response"] = final_message
        trace["total_steps_used"] = run_steps
        trace["session_step_count"] = state.step_count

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
            "steps_used": run_steps,
            "trace": trace,
        }
