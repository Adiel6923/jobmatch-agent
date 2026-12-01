"""Compare passing full conversation history vs. compact context on the same question."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.llm_client import create_llm_client
from src.state import ContextBuilder, SessionState


SIZE_CONSTRAINT = "מתחת ל-50"
CORRECTNESS_RULE = (
    "correct = the answer recommends JOB-104 AND applies the company-size constraint "
    "(mentions 50 or the number of employees). The same rule is applied to both answers."
)


def evaluate_answer(answer: str) -> bool:
    """Judge an answer with one fixed rule, identical for the full and the compact context."""
    recommends_104 = "JOB-104" in answer
    applies_size = bool(re.search(r"(?<!\d)50(?!\d)|עובדים|employees", answer))
    return recommends_104 and applies_size


def describe_lost_info(context: List[Dict[str, str]]) -> str:
    """Report, from the context itself, whether the early free-text constraint survived."""
    joined = "\n".join(m["content"] for m in context)
    if SIZE_CONSTRAINT in joined:
        return "אין אובדן של המגבלה – הבקשה מתור 1 ('לא חברות קטנות מתחת ל-50 עובדים') נמצאת בהקשר."
    return (
        "אבדה ההעדפה מתור 1 ('לא חברות קטנות מתחת ל-50 עובדים'): היא לא נמצאת בהקשר, "
        "כי לא נשמרה כשדה מובנה ב-SessionState ונפלה מחוץ ל-2 ההודעות האחרונות."
    )


def run_context_comparison(prefer_real_llm: bool = False) -> Dict[str, Any]:
    state = SessionState(
        session_id="cmp-session-01",
        candidate_id="CAND-001",
        resume_profile={"skills": ["Python", "SQL", "Docker", "Git"], "years_exp": 2},
        match_scores=[
            {"job_id": "JOB-104", "job_title": "Backend Python Developer", "score": 100},
            {"job_id": "JOB-105", "job_title": "Backend Python Developer", "score": 41},
        ],
    )

    # Multi-turn conversation where an important constraint appears early
    turns = [
        ("user", "שלום, אני מחפש משרת Backend בחיפה. חשוב מאוד: אני לא מעוניין בחברות קטנות מתחת ל-50 עובדים."),
        ("assistant", "הבנתי, אשמור את ההעדפה שלך לחברות מעל 50 עובדים ואבדוק את קורות החיים שלך."),
        ("user", "העליתי את קובץ קורות החיים resume_backend_haifa.txt."),
        ("tool", "parseResume -> skills=['Python','SQL','Docker','Git'], years_exp=2"),
        ("tool", "searchJobs -> found JOB-104 (180 employees) and JOB-105 (15 employees)"),
        ("tool", "calculateMatchScore -> JOB-104: 100%, JOB-105: 41%"),
        ("assistant", "סיימתי לחשב ציוני התאמה עבור המשרות בחיפה."),
        ("user", "איזו משרה מתאימה לי יותר ולמה, תוך התחשבות במגבלה שציינתי בתחילת השיחה?"),
    ]
    for role, content in turns:
        state.add_message(role, content)

    question = turns[-1][1]
    llm = create_llm_client(prefer_real=prefer_real_llm)

    full_ctx = ContextBuilder.build_full_context(state)
    compact_ctx = ContextBuilder.build_compact_context(state, recent_k=2)

    full_chars = sum(len(m["content"]) for m in full_ctx)
    compact_chars = sum(len(m["content"]) for m in compact_ctx)

    full_answer = llm.answer_from_context(full_ctx, question)
    compact_answer = llm.answer_from_context(compact_ctx, question)

    return {
        "llm_mode": llm.mode,
        "question": question,
        "correctness_rule": CORRECTNESS_RULE,
        "full_context": {
            "num_messages": len(full_ctx),
            "num_chars": full_chars,
            "answer": full_answer,
            "correct": evaluate_answer(full_answer),
            "lost_info": describe_lost_info(full_ctx),
        },
        "compact_context": {
            "num_messages": len(compact_ctx),
            "num_chars": compact_chars,
            "answer": compact_answer,
            "correct": evaluate_answer(compact_answer),
            "lost_info": describe_lost_info(compact_ctx),
        },
        "char_reduction_pct": round((1 - compact_chars / full_chars) * 100, 1),
    }


if __name__ == "__main__":
    import sys

    res = run_context_comparison(prefer_real_llm="--real" in sys.argv)
    print(json.dumps(res, ensure_ascii=False, indent=2))
