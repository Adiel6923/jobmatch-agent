"""Milestone 2: LangGraph StateGraph orchestration for JobMatch Agent.

Port of src/state_machine.py (Lesson 4) to LangGraph (Lesson 5):
- Explicit State(TypedDict) with operator.add reducers on accumulating fields.
- Role-separated nodes returning partial updates only.
- Conditional edges matching the Lesson 4 TRANSITIONS table.
- Real human-in-the-loop pauses via interrupt() + Command(resume=...).
- Checkpointer (InMemorySaver) with thread_id isolation and step budget + recursion_limit.
"""

from __future__ import annotations

import functools
import operator
from typing import Annotated, Any, Callable, Dict, List, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

import src.state_machine as l4
from src.state_machine import (
    MAX_ATTEMPTS,
    Run,
    S,
    Step,
    ToolError,
    TRANSITIONS,
    build_tools,
    flaky,
    resolve_step_args,
    signature,
)


# ============================================================ 1. Graph State with Reducers
class State(TypedDict):
    user_texts: Annotated[List[str], operator.add]
    resume_path: str
    candidate_id: str
    intent: str
    slots: Dict[str, Any]
    question: str
    plan: List[Dict[str, Any]]
    cursor: int
    attempts: int
    results: Annotated[List[Dict[str, Any]], operator.add]
    done_calls: Annotated[List[str], operator.add]
    step: int
    max_steps: int
    approved: bool
    answer: str
    status: str                                        # "", DONE, FAILED, STOPPED_BUDGET, STOPPED_LOOP
    event: str
    trace: Annotated[List[str], operator.add]          # "NODE:EVENT" for every node that ran


def new_input(
    text: str,
    resume_path: str = "",
    candidate_id: str = "CAND-001",
    max_steps: int = 8,
) -> State:
    return {
        "user_texts": [text],
        "resume_path": resume_path,
        "candidate_id": candidate_id,
        "intent": "",
        "slots": {},
        "question": "",
        "plan": [],
        "cursor": 0,
        "attempts": 0,
        "results": [],
        "done_calls": [],
        "step": 0,
        "max_steps": max_steps,
        "approved": False,
        "answer": "",
        "status": "",
        "event": "",
        "trace": [],
    }


def as_run(state: State) -> Run:
    return Run(
        user_texts=state["user_texts"],
        resume_path=state["resume_path"],
        candidate_id=state["candidate_id"],
        intent=state["intent"],
        slots=state["slots"],
        question=state["question"],
        plan=[Step(**p) for p in state["plan"]],
        cursor=state["cursor"],
        attempts=state["attempts"],
        results=state["results"],
        done_calls=state["done_calls"],
        step=state["step"],
        max_steps=state["max_steps"],
        approved=state["approved"],
    )


def traced(name: str):
    def deco(fn: Callable[[State], Dict[str, Any]]):
        @functools.wraps(fn)
        def wrapper(state: State) -> Dict[str, Any]:
            upd = fn(state)
            label = f"{name}:{upd['event']}" if "event" in upd else name
            return {**upd, "trace": [label]}
        return wrapper
    return deco


# ============================================================ 2. Nodes (partial updates only)
def make_nodes(tools: Dict[str, Callable]):
    @traced("CLASSIFY")
    def classify_node(state: State) -> Dict[str, Any]:
        event, upd = l4.classify(as_run(state), tools)
        return {**upd, "event": event.value}

    @traced("PLAN")
    def plan_node(state: State) -> Dict[str, Any]:
        event, upd = l4.make_plan(as_run(state), tools)
        return {**upd, "plan": [s.model_dump() for s in upd["plan"]], "event": event.value}

    @traced("ASK_USER")
    def ask_user_node(state: State) -> Dict[str, Any]:
        reply = interrupt({"question": state["question"]})
        return {"user_texts": [str(reply)], "question": "", "event": "USER_REPLIED"}

    @traced("AWAIT_APPROVAL")
    def await_approval_node(state: State) -> Dict[str, Any]:
        # Rule from Lesson 5: NO side-effecting tool call before interrupt().
        decision = interrupt({"question": state["question"]})
        return {
            "approved": bool(decision),
            "question": "",
            "event": "APPROVED" if decision else "REJECTED",
        }

    @traced("EXECUTE")
    def execute_node(state: State) -> Dict[str, Any]:
        if state["step"] >= state["max_steps"]:
            return {"event": "BUDGET_EXHAUSTED"}

        step = Step(**state["plan"][state["cursor"]])
        sig = signature(step)
        if sig in state["done_calls"]:
            return {"event": "LOOP_DETECTED"}

        if step.needs_approval and not state["approved"]:
            scores = [r for r in state["results"] if r.get("tool") == "calculateMatchScore" and "error" not in r]
            top = max(scores, key=lambda x: x.get("score", 0)) if scores else {}
            job_label = f"{top.get('job_id', 'top job')} (ציון {top.get('score', '?')}%)"
            return {
                "event": "NEEDS_APPROVAL",
                "question": f"האם לאשר הגשת מועמדות למשרה {job_label} באמצעות {step.tool}?",
            }

        try:
            resolved_args = resolve_step_args(step, state["results"], state["candidate_id"])
            result = tools[step.tool](**resolved_args)
        except ToolError as e:
            attempts = state["attempts"] + 1
            upd = {
                "step": state["step"] + 1,
                "attempts": attempts,
                "results": [{"tool": step.tool, "error": e.code}],
            }
            retry = e.retryable and attempts < MAX_ATTEMPTS
            return {**upd, "event": "STEP_RETRY" if retry else "STEP_FAILED"}

        cursor = state["cursor"] + 1
        return {
            "step": state["step"] + 1,
            "attempts": 0,
            "approved": False,
            "cursor": cursor,
            "results": [{"tool": step.tool, **result}],
            "done_calls": [sig],
            "event": "PLAN_DONE" if cursor >= len(state["plan"]) else "STEP_OK",
        }

    @traced("RESPOND")
    def respond_node(state: State) -> Dict[str, Any]:
        event, upd = l4.respond(as_run(state), tools)
        return {"answer": upd["answer"], "status": "DONE", "event": event.value}

    def make_terminal_node(name: str, message: str):
        @traced(name)
        def node(state: State) -> Dict[str, Any]:
            return {"status": name, "answer": message}
        return node

    return {
        "classify": classify_node,
        "ask_user": ask_user_node,
        "plan": plan_node,
        "execute": execute_node,
        "await_approval": await_approval_node,
        "respond": respond_node,
        "failed": make_terminal_node("FAILED", "התהליך נעצר: אחד הכלים נכשל לאחר מיצוי ניסיונות או כשל קבוע."),
        "stopped_budget": make_terminal_node("STOPPED_BUDGET", "התהליך נעצר בצורה מבוקרת: תקציב הצעדים הסתיים."),
        "stopped_loop": make_terminal_node("STOPPED_LOOP", "התהליך נעצר בצורה מבוקרת: זוהתה חזרה על אותה קריאה לכלי."),
    }


# ============================================================ 3. Conditional edges (matching TRANSITIONS)
AFTER_CLASSIFY = {
    "INTENT_UNKNOWN": "ask_user",
    "SLOTS_MISSING": "ask_user",
    "SLOTS_OK": "plan",
}

AFTER_EXECUTE = {
    "STEP_OK": "execute",
    "STEP_RETRY": "execute",
    "PLAN_DONE": "respond",
    "STEP_FAILED": "failed",
    "NEEDS_APPROVAL": "await_approval",
    "BUDGET_EXHAUSTED": "stopped_budget",
    "LOOP_DETECTED": "stopped_loop",
}

AFTER_APPROVAL = {
    "APPROVED": "execute",
    "REJECTED": "respond",
}


def by_event(state: State) -> str:
    return state["event"]


def build_graph(tools: Optional[Dict[str, Callable]] = None, checkpointer=None):
    active_tools = tools or build_tools()
    nodes = make_nodes(active_tools)

    b = StateGraph(State)
    for name, fn in nodes.items():
        b.add_node(name, fn)

    b.add_edge(START, "classify")
    b.add_conditional_edges("classify", by_event, AFTER_CLASSIFY)
    b.add_edge("ask_user", "classify")
    b.add_edge("plan", "execute")
    b.add_conditional_edges("execute", by_event, AFTER_EXECUTE)
    b.add_conditional_edges("await_approval", by_event, AFTER_APPROVAL)
    b.add_edge("respond", END)
    for terminal in ("failed", "stopped_budget", "stopped_loop"):
        b.add_edge(terminal, END)

    return b.compile(checkpointer=checkpointer)


# ============================================================ 4. Helpers for running, streaming & diagram
def config(thread_id: str, recursion_limit: int = 25, **extra) -> Dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit, **extra}


def question_of(out: Dict[str, Any]) -> Optional[str]:
    pending = out.get("__interrupt__")
    return pending[0].value["question"] if pending else None


def get_mermaid_diagram() -> str:
    return build_graph().get_graph().draw_mermaid()


def collect_stream_updates(graph, payload: Any, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Runs graph.stream(..., stream_mode='updates') and returns serializable trace records."""
    updates: List[Dict[str, Any]] = []
    for chunk in graph.stream(payload, cfg, stream_mode="updates"):
        entry: Dict[str, Any] = {}
        for node_name, delta in chunk.items():
            if node_name == "__interrupt__":
                entry["__interrupt__"] = [item.value for item in delta]
            else:
                entry[node_name] = delta
        updates.append(entry)
    return updates
