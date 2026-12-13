"""Lesson 4 state machine for JobMatch Agent (kept for Lesson 5 LangGraph port & comparison).

Defines explicit states (S), events (E), the TRANSITIONS table, the Run model,
and deterministic handlers (classify, make_plan, execute, respond) wrapping src/tools.py.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.tools import ToolRegistry

MAX_ATTEMPTS = 3
MIN_ELIGIBLE_SCORE = 70


class ToolError(Exception):
    """Structured tool error separating retryable (TRANSIENT) from non-retryable (PERMANENT)."""

    def __init__(self, code: str, retryable: bool = False, message: str = ""):
        super().__init__(message or code)
        self.code = code
        self.retryable = retryable
        self.message = message or code


class S(str, Enum):
    START = "START"
    CLASSIFY = "CLASSIFY"
    ASK_USER = "ASK_USER"              # pause
    PLAN = "PLAN"
    EXECUTE = "EXECUTE"
    AWAIT_APPROVAL = "AWAIT_APPROVAL"  # pause
    RESPOND = "RESPOND"
    DONE = "DONE"                      # terminal
    FAILED = "FAILED"                  # terminal
    STOPPED_BUDGET = "STOPPED_BUDGET"  # terminal
    STOPPED_LOOP = "STOPPED_LOOP"      # terminal


class E(str, Enum):
    USER_MESSAGE = "USER_MESSAGE"
    INTENT_UNKNOWN = "INTENT_UNKNOWN"
    SLOTS_MISSING = "SLOTS_MISSING"
    SLOTS_OK = "SLOTS_OK"
    USER_REPLIED = "USER_REPLIED"
    PLAN_READY = "PLAN_READY"
    STEP_OK = "STEP_OK"
    STEP_RETRY = "STEP_RETRY"
    PLAN_DONE = "PLAN_DONE"
    STEP_FAILED = "STEP_FAILED"
    NEEDS_APPROVAL = "NEEDS_APPROVAL"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    LOOP_DETECTED = "LOOP_DETECTED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    ANSWER_SENT = "ANSWER_SENT"


PAUSING = {S.ASK_USER, S.AWAIT_APPROVAL}
TERMINAL = {S.DONE, S.FAILED, S.STOPPED_BUDGET, S.STOPPED_LOOP}

TRANSITIONS: Dict[Tuple[S, E], S] = {
    (S.START, E.USER_MESSAGE): S.CLASSIFY,
    (S.CLASSIFY, E.INTENT_UNKNOWN): S.ASK_USER,
    (S.CLASSIFY, E.SLOTS_MISSING): S.ASK_USER,
    (S.CLASSIFY, E.SLOTS_OK): S.PLAN,
    (S.ASK_USER, E.USER_REPLIED): S.CLASSIFY,
    (S.PLAN, E.PLAN_READY): S.EXECUTE,
    (S.EXECUTE, E.STEP_OK): S.EXECUTE,
    (S.EXECUTE, E.STEP_RETRY): S.EXECUTE,
    (S.EXECUTE, E.PLAN_DONE): S.RESPOND,
    (S.EXECUTE, E.STEP_FAILED): S.FAILED,
    (S.EXECUTE, E.NEEDS_APPROVAL): S.AWAIT_APPROVAL,
    (S.EXECUTE, E.BUDGET_EXHAUSTED): S.STOPPED_BUDGET,
    (S.EXECUTE, E.LOOP_DETECTED): S.STOPPED_LOOP,
    (S.AWAIT_APPROVAL, E.APPROVED): S.EXECUTE,
    (S.AWAIT_APPROVAL, E.REJECTED): S.RESPOND,
    (S.RESPOND, E.ANSWER_SENT): S.DONE,
}


class Step(BaseModel):
    tool: str
    args: Dict[str, Any] = Field(default_factory=dict)
    needs_approval: bool = False


class Run(BaseModel):
    state: S = S.START
    user_texts: List[str] = Field(default_factory=list)
    resume_path: str = ""
    candidate_id: str = "CAND-001"
    intent: str = ""
    slots: Dict[str, Any] = Field(default_factory=dict)
    question: str = ""
    plan: List[Step] = Field(default_factory=list)
    cursor: int = 0
    attempts: int = 0
    results: List[Dict[str, Any]] = Field(default_factory=list)
    done_calls: List[str] = Field(default_factory=list)
    step: int = 0
    max_steps: int = 8
    approved: bool = False
    answer: str = ""
    trace: List[Tuple[str, str, str]] = Field(default_factory=list)


def signature(step: Step) -> str:
    return f"{step.tool}:{json.dumps(step.args, sort_keys=True, ensure_ascii=False)}"


# ============================================================ Tool adapters over src/tools.py
LOCATION_ALIASES = {
    "tel aviv": "תל אביב",
    "תל אביב": "Tel Aviv",
    "haifa": "חיפה",
    "חיפה": "Haifa",
    "jerusalem": "ירושלים",
    "ירושלים": "Jerusalem",
    "remote": "מרחוק",
    "מרחוק": "Remote",
    "herzliya": "הרצליה",
    "הרצליה": "Herzliya",
    "raanana": "רעננה",
    "רעננה": "Raanana",
    "ramat gan": "רמת גן",
    "רמת גן": "Ramat Gan",
    "petah tikva": "פתח תקווה",
    "פתח תקווה": "Petah Tikva",
    "beer sheva": "באר שבע",
    "באר שבע": "Beer Sheva",
}


def _unwrap_tool_result(res: Any) -> Dict[str, Any]:
    """Converts ToolResult from src/tools.py into plain dict or raises ToolError."""
    if isinstance(res, dict):
        if res.get("ok") is False:
            err_type = str(res.get("error_category") or res.get("error_type") or "PERMANENT").upper()
            raise ToolError(
                code=str(res.get("error_code") or res.get("error") or "tool_error"),
                retryable=(err_type == "TRANSIENT"),
                message=str(res.get("error_message") or res.get("error") or ""),
            )
        return res.get("data", res)

    ok = getattr(res, "ok", True)
    if not ok:
        raw_err = getattr(res, "error_category", None) or getattr(res, "error_type", "PERMANENT")
        err_type = str(getattr(raw_err, "value", raw_err)).upper()
        msg = str(getattr(res, "error_message", None) or getattr(res, "error", "tool_error"))
        raise ToolError(code=msg, retryable=(err_type == "TRANSIENT"), message=msg)

    data = getattr(res, "data", None)
    if isinstance(data, BaseModel):
        return data.model_dump()
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        return {"items": data}
    return {"value": data}


def build_tools(registry: Optional[ToolRegistry] = None) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Wraps all 4 approved JobMatch Agent tools from src/tools.py."""
    reg = registry or ToolRegistry()

    def _call(tool_name: str):
        def _fn(**kwargs: Any) -> Dict[str, Any]:
            res = reg.execute(tool_name, kwargs)
            data = _unwrap_tool_result(res)
            if tool_name == "searchJobs":
                jobs = data.get("jobs") or data.get("results") or data.get("matches") or data.get("items") or []
                loc = str(kwargs.get("location", "")).strip()
                alt = LOCATION_ALIASES.get(loc.lower()) or LOCATION_ALIASES.get(loc)
                if not jobs and alt:
                    res = reg.execute(tool_name, {**kwargs, "location": alt})
                    data = _unwrap_tool_result(res)
            return data
        return _fn

    return {
        "parseResume": _call("parseResume"),
        "searchJobs": _call("searchJobs"),
        "calculateMatchScore": _call("calculateMatchScore"),
        "submitApplication": _call("submitApplication"),
    }


def flaky(fail_times: int, tool: Callable[..., Dict[str, Any]], code: str = "transient_timeout"):
    """[MOCK] Wraps a tool to raise a retryable ToolError `fail_times` times before succeeding."""
    remaining = {"n": fail_times}

    def _wrapped(**kwargs: Any) -> Dict[str, Any]:
        if remaining["n"] > 0:
            remaining["n"] -= 1
            raise ToolError(code=code, retryable=True, message=f"[MOCK] {code}")
        return tool(**kwargs)

    return _wrapped


# ============================================================ Slot extraction & handlers
KNOWN_ROLES = {
    "backend": "Backend Developer",
    "python": "Backend Developer",
    "frontend": "Frontend Developer",
    "data": "Data Analyst",
    "analyst": "Data Analyst",
    "devops": "DevOps Engineer",
    "fullstack": "Fullstack Developer",
    "full-stack": "Fullstack Developer",
    "qa": "QA Engineer",
}

KNOWN_LOCATIONS = {
    "tel aviv": "Tel Aviv",
    "תל אביב": "Tel Aviv",
    "haifa": "Haifa",
    "חיפה": "Haifa",
    "jerusalem": "Jerusalem",
    "ירושלים": "Jerusalem",
    "remote": "Remote",
    "מרחוק": "Remote",
    "herzliya": "Herzliya",
    "הרצליה": "Herzliya",
    "raanana": "Raanana",
    "רעננה": "Raanana",
}


def _extract_slots(texts: List[str], existing: Dict[str, Any]) -> Dict[str, Any]:
    slots = dict(existing)
    raw_joined = " ".join(texts)

    m_path = re.search(r"(data/[\w\-./]+\.(?:txt|md))", raw_joined)
    if m_path:
        slots["resume_path"] = m_path.group(1)

    text_without_paths = re.sub(r"data/[\w\-./]+\.(?:txt|md)", " ", raw_joined).lower()

    for kw, role in KNOWN_ROLES.items():
        if kw in text_without_paths:
            slots["role"] = role
            break

    for kw, loc in KNOWN_LOCATIONS.items():
        if kw in text_without_paths:
            slots["location"] = loc
            break

    return slots


def classify(run: Run, tools: Dict[str, Callable]) -> Tuple[E, Dict[str, Any]]:
    text = " ".join(run.user_texts).lower()
    slots = _extract_slots(run.user_texts, run.slots)
    if run.resume_path and "resume_path" not in slots:
        slots["resume_path"] = run.resume_path

    wants_job = any(
        w in text
        for w in (
            "job", "match", "apply", "resume", "cv", "backend", "frontend", "data",
            "devops", "fullstack", "משרה", "משרות", "מועמדות", "קו\"ח", "קורות חיים", "עבודה",
        )
    ) or bool(slots.get("resume_path"))

    if not wants_job:
        return E.INTENT_UNKNOWN, {
            "intent": "",
            "slots": slots,
            "question": "במה אוכל לעזור? ניתן לבקש חיפוש משרות, חישוב התאמה והגשת מועמדות לפי קורות חיים.",
        }

    intent = "job_match_and_apply"
    missing = []
    if not slots.get("resume_path"):
        missing.append("נתיב קובץ קורות חיים (למשל data/synthetic_resumes/resume_backend_tlv.txt)")
    if not slots.get("role"):
        missing.append("תפקיד מבוקש (למשל Backend / Data / Frontend)")
    if not slots.get("location"):
        missing.append("אזור מועדף (למשל Tel Aviv / Haifa / Remote)")

    if missing:
        return E.SLOTS_MISSING, {
            "intent": intent,
            "slots": slots,
            "question": "חסרים פרטים כדי להתחיל: " + ", ".join(missing) + ". אנא השלם אותם.",
        }

    return E.SLOTS_OK, {"intent": intent, "slots": slots, "question": ""}


def make_plan(run: Run, tools: Dict[str, Callable]) -> Tuple[E, Dict[str, Any]]:
    slots = run.slots
    plan = [
        Step(tool="parseResume", args={"file_path": slots["resume_path"]}),
        Step(tool="searchJobs", args={"role": slots["role"], "location": slots["location"], "max_results": 3}),
        Step(tool="calculateMatchScore", args={"from_search": True}),
        Step(tool="submitApplication", args={"from_scores": True}, needs_approval=True),
    ]
    return E.PLAN_READY, {"plan": plan, "cursor": 0, "attempts": 0}


def resolve_step_args(step: Step, results: List[Dict[str, Any]], candidate_id: str) -> Dict[str, Any]:
    """Resolves dynamic arguments for calculateMatchScore and submitApplication from prior results."""
    args = dict(step.args)

    if step.tool == "calculateMatchScore" and args.pop("from_search", False):
        profile = next((r for r in results if r.get("tool") == "parseResume" and "error" not in r), {})
        search = next((r for r in results if r.get("tool") == "searchJobs" and "error" not in r), {})
        jobs = search.get("jobs") or search.get("results") or search.get("matches") or search.get("items") or []
        if not jobs:
            raise ToolError(code="no_jobs_found", retryable=False, message="No jobs found to score")
        top_job_id = jobs[0]["job_id"]
        return {
            "candidate_skills": profile.get("skills", []),
            "candidate_exp": profile.get("years_exp", 0) or 0,
            "job_id": top_job_id,
        }

    if step.tool == "submitApplication" and args.pop("from_scores", False):
        scores = [r for r in results if r.get("tool") == "calculateMatchScore" and "error" not in r]
        eligible = sorted([s for s in scores if s.get("score", 0) >= MIN_ELIGIBLE_SCORE],
                          key=lambda x: x["score"], reverse=True)
        if not eligible:
            raise ToolError(code="score_below_threshold", retryable=False, message="No job scored >= 70")
        best = eligible[0]
        return {
            "candidate_id": candidate_id or "CAND-001",
            "job_id": best["job_id"],
            "score": best["score"],
            "cover_letter": f"Application for {best['job_id']} ({best.get('job_title', '')}).",
            "user_approved": True,
        }

    return args


def respond(run: Run, tools: Dict[str, Callable]) -> Tuple[E, Dict[str, Any]]:
    submitted = next((r for r in run.results if r.get("tool") == "submitApplication" and "error" not in r), None)
    scored = [r for r in run.results if r.get("tool") == "calculateMatchScore" and "error" not in r]

    if submitted:
        app_id = submitted.get("application_id", submitted.get("job_id", "OK"))
        return E.ANSWER_SENT, {
            "answer": f"המועמדות הוגשה בהצלחה למשרה {submitted.get('job_id')} (מזהה הגשה: {app_id})."
        }

    if scored:
        best = max(scored, key=lambda x: x.get("score", 0))
        return E.ANSWER_SENT, {
            "answer": (
                f"נמצאה התאמה למשרה {best.get('job_id')} ({best.get('job_title', '')}) "
                f"בציון {best.get('score')}%, אך המועמדות לא הוגשה (נדחתה על ידי המשתמש)."
            )
        }

    return E.ANSWER_SENT, {"answer": "התהליך הסתיים ללא הגשת מועמדות."}


def execute(run: Run, tools: Dict[str, Callable]) -> Tuple[E, Dict[str, Any]]:
    if run.step >= run.max_steps:
        return E.BUDGET_EXHAUSTED, {}
    step = run.plan[run.cursor]
    sig = signature(step)
    if sig in run.done_calls:
        return E.LOOP_DETECTED, {}
    if step.needs_approval and not run.approved:
        return E.NEEDS_APPROVAL, {"question": f"האם לאשר הפעלת כלי כתיבה {step.tool}?"}
    try:
        resolved_args = resolve_step_args(step, run.results, run.candidate_id)
        result = tools[step.tool](**resolved_args)
    except ToolError as e:
        attempts = run.attempts + 1
        upd = {
            "step": run.step + 1,
            "attempts": attempts,
            "results": run.results + [{"tool": step.tool, "error": e.code}],
        }
        retry = e.retryable and attempts < MAX_ATTEMPTS
        return (E.STEP_RETRY if retry else E.STEP_FAILED), upd

    cursor = run.cursor + 1
    upd = {
        "step": run.step + 1,
        "attempts": 0,
        "approved": False,
        "cursor": cursor,
        "results": run.results + [{"tool": step.tool, **result}],
        "done_calls": run.done_calls + [sig],
    }
    return (E.PLAN_DONE if cursor >= len(run.plan) else E.STEP_OK), upd


HANDLERS = {
    S.CLASSIFY: classify,
    S.PLAN: make_plan,
    S.EXECUTE: execute,
    S.RESPOND: respond,
}


def advance(run: Run, event: E, updates: Dict[str, Any]) -> Run:
    nxt = TRANSITIONS.get((run.state, event))
    if nxt is None:
        raise ValueError(f"illegal transition: {run.state.value} --{event.value}-->")
    return run.model_copy(
        update={**updates, "state": nxt, "trace": run.trace + [(run.state.value, event.value, nxt.value)]}
    )


def run_until_pause(run: Run, tools: Optional[Dict[str, Callable]] = None, hard_limit: int = 100) -> Run:
    active_tools = tools or build_tools()
    for _ in range(hard_limit):
        if run.state in TERMINAL or run.state in PAUSING:
            return run
        if run.state == S.START:
            run = advance(run, E.USER_MESSAGE, {})
            continue
        event, updates = HANDLERS[run.state](run, active_tools)
        run = advance(run, event, updates)
    raise RuntimeError("hard limit reached")
