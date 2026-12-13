"""Milestone 2: LangGraph model-tools loop (llm_call <-> tool_node) for JobMatch Agent.

Implements the classic Lesson 5 agent loop over all 4 approved JobMatch tools:
    START -> llm_call --(tool_calls)--> tool_node --> llm_call ...
                      --(budget out)--> stopped_budget --> END
                      --(no calls)----> END

Runs offline with a deterministic scripted/mock model by default (no API key),
and switches llm_call to real Gemini (google-genai) when GEMINI_API_KEY is supplied.
"""

from __future__ import annotations

import json
import operator
import os
from src.llm_client import DEFAULT_GEMINI_MODEL
from typing import Annotated, Any, Callable, Dict, List, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from src.state_machine import ToolError, build_tools


class AgentLoopState(TypedDict):
    messages: Annotated[List[Dict[str, Any]], operator.add]   # reducer appends conversation & tool turns
    pending_tool_calls: List[Dict[str, Any]]
    results: Annotated[List[Dict[str, Any]], operator.add]
    trace: Annotated[List[str], operator.add]
    step: int
    max_steps: int
    status: str                                               # "", DONE, STOPPED_BUDGET
    answer: str
    model_mode: str                                           # "mock" or "gemini"


def new_loop_input(user_message: str, max_steps: int = 6) -> AgentLoopState:
    return {
        "messages": [{"role": "user", "content": user_message}],
        "pending_tool_calls": [],
        "results": [],
        "trace": [],
        "step": 0,
        "max_steps": max_steps,
        "status": "",
        "answer": "",
        "model_mode": "mock",
    }


def _scripted_model(state: AgentLoopState) -> Dict[str, Any]:
    """[MOCK] Deterministic model-tools policy for offline runs and automated tests."""
    called = [r["tool"] for r in state["results"]]
    last_msg = state["messages"][-1]

    # If the previous tool returned an error, the model sees it as DATA and replies gracefully
    if last_msg.get("role") == "tool" and "error" in last_msg.get("content", {}):
        err = last_msg["content"]["error"]
        return {
            "tool_calls": [],
            "content": f"לא ניתן להשלים את הבקשה כי הכלי החזיר שגיאה: {err}.",
        }

    if "parseResume" not in called:
        return {
            "tool_calls": [
                {"id": "call_1", "name": "parseResume", "args": {"file_path": "data/synthetic_resumes/resume_backend_tlv.txt"}}
            ],
            "content": "",
        }

    if "searchJobs" not in called:
        return {
            "tool_calls": [
                {"id": "call_2", "name": "searchJobs", "args": {"role": "Backend Developer", "location": "Tel Aviv", "max_results": 3}}
            ],
            "content": "",
        }

    if "calculateMatchScore" not in called:
        profile = next((r["data"] for r in state["results"] if r["tool"] == "parseResume" and "data" in r), {})
        search = next((r["data"] for r in state["results"] if r["tool"] == "searchJobs" and "data" in r), {})
        jobs = search.get("jobs") or search.get("results") or search.get("matches") or search.get("items") or []
        if not jobs:
            return {"tool_calls": [], "content": "לא נמצאו משרות מתאימות במאגר."}
        return {
            "tool_calls": [
                {
                    "id": "call_3",
                    "name": "calculateMatchScore",
                    "args": {
                        "candidate_skills": profile.get("skills", []),
                        "candidate_exp": profile.get("years_exp", 0) or 0,
                        "job_id": jobs[0]["job_id"],
                    },
                }
            ],
            "content": "",
        }

    score_entry = next((r["data"] for r in state["results"] if r["tool"] == "calculateMatchScore" and "data" in r), {})
    return {
        "tool_calls": [],
        "content": (
            f"נמצאה התאמה למשרה {score_entry.get('job_id', 'JOB-104')} "
            f"בציון {score_entry.get('score', '?')}%. "
            "להגשת מועמדות (submitApplication) נדרש אישור משתמש מפורש."
        ),
    }


def _gemini_model(state: AgentLoopState, api_key: str, model_name: str) -> Dict[str, Any]:
    """Real Gemini decision step inside the LangGraph llm_call node (via google-genai)."""
    from google import genai

    client = genai.Client(api_key=api_key)
    system_prompt = (
        "You are JobMatch Agent running inside a LangGraph model-tools loop.\n"
        "Available tools (call ONE at a time):\n"
        "1. parseResume(file_path)\n"
        "2. searchJobs(role, location, max_results)\n"
        "3. calculateMatchScore(candidate_skills, candidate_exp, job_id)\n"
        "4. submitApplication(candidate_id, job_id, score, cover_letter, user_approved) - NEVER call without explicit user approval.\n"
        "Respond ONLY with valid JSON in one of these two formats:\n"
        '{"tool_calls": [{"id": "call_x", "name": "<tool>", "args": {...}}], "content": ""}\n'
        'OR when finished:\n'
        '{"tool_calls": [], "content": "<final answer in Hebrew>"}'
    )
    prompt = f"{system_prompt}\n\nConversation & tool history:\n{json.dumps(state['messages'], ensure_ascii=False)}"
    resp = client.models.generate_content(model=model_name, contents=prompt)
    raw = (resp.text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").lstrip("json").strip()
    parsed = json.loads(raw)
    return {
        "tool_calls": parsed.get("tool_calls", []),
        "content": parsed.get("content", ""),
    }


def build_model_loop_graph(
    tools: Optional[Dict[str, Callable]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    checkpointer=None,
):
    """Builds the LangGraph model-tools loop (mock by default, Gemini when api_key is provided)."""
    active_tools = tools or build_tools()
    resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
    resolved_model = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    def llm_call(state: AgentLoopState) -> Dict[str, Any]:
        if state["step"] >= state["max_steps"]:
            return {
                "pending_tool_calls": [],
                "status": "STOPPED_BUDGET",
                "trace": ["LLM_CALL:BUDGET_EXHAUSTED"],
            }

        mode = "mock"
        if resolved_key:
            try:
                decision = _gemini_model(state, resolved_key, resolved_model)
                mode = "gemini"
            except Exception:
                decision = _scripted_model(state)
                mode = "mock_fallback"
        else:
            decision = _scripted_model(state)

        tool_calls = decision.get("tool_calls", [])
        content = decision.get("content", "")

        if tool_calls:
            names = ",".join(c["name"] for c in tool_calls)
            return {
                "messages": [{"role": "assistant", "content": content, "tool_calls": tool_calls}],
                "pending_tool_calls": tool_calls,
                "model_mode": mode,
                "trace": [f"LLM_CALL:TOOL_CALLS({names})[{mode}]"],
            }

        return {
            "messages": [{"role": "assistant", "content": content, "tool_calls": []}],
            "pending_tool_calls": [],
            "status": "DONE",
            "answer": content,
            "model_mode": mode,
            "trace": [f"LLM_CALL:FINAL_ANSWER[{mode}]"],
        }

    def tool_node(state: AgentLoopState) -> Dict[str, Any]:
        new_messages: List[Dict[str, Any]] = []
        new_results: List[Dict[str, Any]] = []
        trace_entries: List[str] = []
        step = state["step"]

        for call in state["pending_tool_calls"]:
            name = call["name"]
            args = call.get("args", {})
            step += 1
            try:
                if name not in active_tools:
                    raise ToolError(code=f"unknown_tool:{name}", retryable=False)
                data = active_tools[name](**args)
                new_messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": data})
                new_results.append({"tool": name, "data": data})
                trace_entries.append(f"TOOL_NODE:{name}:OK")
            except ToolError as e:
                err_payload = {"error": e.code, "retryable": e.retryable}
                new_messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": err_payload})
                new_results.append({"tool": name, "error": e.code})
                trace_entries.append(f"TOOL_NODE:{name}:ERROR({e.code})")

        return {
            "messages": new_messages,
            "results": new_results,
            "pending_tool_calls": [],
            "step": step,
            "trace": trace_entries,
        }

    def stopped_budget(state: AgentLoopState) -> Dict[str, Any]:
        return {
            "status": "STOPPED_BUDGET",
            "answer": "הלולאה נעצרה בצורה מבוקרת: תקציב הצעדים הסתיים.",
            "trace": ["STOPPED_BUDGET"],
        }

    def should_continue(state: AgentLoopState) -> str:
        if state["status"] == "STOPPED_BUDGET":
            return "stopped_budget"
        if state["pending_tool_calls"]:
            return "tool_node"
        return END

    b = StateGraph(AgentLoopState)
    b.add_node("llm_call", llm_call)
    b.add_node("tool_node", tool_node)
    b.add_node("stopped_budget", stopped_budget)

    b.add_edge(START, "llm_call")
    b.add_conditional_edges(
        "llm_call",
        should_continue,
        {"tool_node": "tool_node", "stopped_budget": "stopped_budget", END: END},
    )
    b.add_edge("tool_node", "llm_call")
    b.add_edge("stopped_budget", END)

    return b.compile(checkpointer=checkpointer or InMemorySaver())
