<div dir="rtl">

# אבן דרך 2 – תזמור ב-LangGraph ודוח התקדמות: JobMatch Agent

**המכללה האקדמית עמק יזרעאל | החוג למערכות מידע | קורס סוכני AI (תשפ"ז – סמסטר א')**  
**מרצה:** מר סאלח אבו שאהין | **תאריך:** 13.12.2026  
**שמות המגישים:** עדיאל חמו, דרור יוגב

---

## 1. תרשים הגרף (`src/graph.py`)

</div>

<div dir="ltr">

```mermaid
flowchart TD
    START([START]) --> classify[classify]
    classify -->|SLOTS_MISSING / INTENT_UNKNOWN| ask_user[ask_user<br/>interrupt]
    ask_user -->|USER_REPLIED| classify
    classify -->|SLOTS_OK| plan[plan]
    plan -->|PLAN_READY| execute[execute]
    execute -->|STEP_OK / STEP_RETRY| execute
    execute -->|NEEDS_APPROVAL| await_approval[await_approval<br/>interrupt]
    await_approval -->|APPROVED| execute
    await_approval -->|REJECTED| respond[respond]
    execute -->|PLAN_DONE| respond
    execute -->|STEP_FAILED| failed[failed]
    execute -->|BUDGET_EXHAUSTED| stopped_budget[stopped_budget]
    execute -->|LOOP_DETECTED| stopped_loop[stopped_loop]
    respond --> END([END])
    failed --> END
    stopped_budget --> END
    stopped_loop --> END
