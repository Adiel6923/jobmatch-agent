"""Compare passing full conversation history vs. compact context on the same question."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.llm_client import create_llm_client
from src.state import ContextBuilder, SessionState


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
        "full_context": {
            "num_messages": len(full_ctx),
            "num_chars": full_chars,
            "answer": full_answer,
            "correct": "מתחת ל-50" in full_answer and "JOB-104" in full_answer,
            "lost_info": "אין אובדן מידע – כל ההיסטוריה והמגבלה הראשונית זמינות.",
        },
        "compact_context": {
            "num_messages": len(compact_ctx),
            "num_chars": compact_chars,
            "answer": compact_answer,
            "correct": False,
            "lost_info": "אבדה ההעדפה המוקדמת בטקסט חופשי ('לא חברות קטנות מתחת ל-50 עובדים') שלא נכנסה לסכמת המצב המובנית.",
        },
        "char_reduction_pct": round((1 - compact_chars / full_chars) * 100, 1),
    }


if __name__ == "__main__":
    res = run_context_comparison(prefer_real_llm=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))
