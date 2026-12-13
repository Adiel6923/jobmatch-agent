<div dir="rtl">

# אבן דרך 2 – תזמור ב-LangGraph ודוח התקדמות: JobMatch Agent

**המכללה האקדמית עמק יזרעאל | החוג למערכות מידע | קורס סוכני AI (תשפ"ז – סמסטר א')**  
**מרצה:** מר סאלח אבו שאהין | **תאריך:** 13.12.2026  
**שמות המגישים:** עדיאל חמו, דרור יוגב

---

## 1. תרשימי הגרפים

### 1.1 גרף מכונת המצבים (`src/graph.py`)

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
```

</div>

<div dir="rtl">

### 1.2 גרף לולאת מודל–כלים (`src/model_loop_graph.py`)

</div>

<div dir="ltr">

```mermaid
flowchart TD
    START([START]) --> llm_call[llm_call<br/>gemini-3.8-flash / mock]
    llm_call -->|tool_calls| tool_node[tool_node<br/>parseResume / searchJobs / calculateMatchScore / submitApplication]
    tool_node --> llm_call
    llm_call -->|budget exhausted| stopped_budget[stopped_budget]
    stopped_budget --> END([END])
    llm_call -->|final answer| END
```

</div>

<div dir="rtl">

---

## 2. השוואה לשיעור 4 (תזמור גרפי, מצב, Checkpointer וטיפול בכשלים)

| היבט | אבן דרך 1 (לולאה ידנית) | אבן דרך 2 (תזמור ב-LangGraph) |
| :--- | :--- | :--- |
| **ניהול מצב (State)** | אובייקט מצב מנוהל ידנית בתוך לולאת הסוכן | `StateGraph` עם סכימת מצב מוגדרת ו-reducers מצטברים (`operator.add`) |
| **זיכרון ושחזור (Checkpointing)** | שמירה ידנית של היסטוריה לקובץ | `InMemorySaver` מובנה עם `thread_id` לבידוד שיחות והמשכיות |
| **אישור אנושי (Human-in-the-Loop)** | עצירה מותנית בקוד הסוכן | צומתי `interrupt` ייעודיים (`ask_user`, `await_approval`) וחידוש מאותה נקודה |
| **כשלים, תקציב ולולאות** | טיפול מקומי בחריגות ובמונה צעדים | צומתי עצירה מפורשים (`failed`, `stopped_budget`, `stopped_loop`) והחזרת שגיאת כלי למודל כנתון |
| **עקבות (Traces)** | לוג צעדים בסיסי | 5 קובצי JSON מובנים המכסים הצלחה, מידע חסר, כשל זמני, חריגת תקציב ו-threads |

---

## 3. עקבות הרצה (Traces)

הפקת כל העקבות מתבצעת בפקודה אחת:

</div>

<div dir="ltr">

```bash
python -m src.generate_m2_traces
```

</div>

<div dir="rtl">

הקבצים נשמרים תחת `docs/traces/`:
* `docs/traces/m2_trace_success.json` – מסלול תקין מקצה לקצה כולל אישור משתמש.
* `docs/traces/m2_trace_missing_info.json` – זיהוי מידע חסר ועצירה ב-`ask_user` ללא המצאת נתונים.
* `docs/traces/m2_trace_transient_failure.json` – טיפול בכשל זמני וניסיון חוזר (`STEP_RETRY`).
* `docs/traces/m2_trace_budget_exhausted.json` – עצירה מבוקרת בצומת `stopped_budget` במיצוי תקציב הצעדים.
* `docs/traces/m2_trace_checkpointer_threads.json` – בידוד ושמירת מצב בין `thread_id` שונים באמצעות `InMemorySaver`.

---

## 4. דוח התקדמות, מודל ובדיקות איכות

* **מה הושלם באבן דרך 2:**
  * מימוש מכונת המצבים ב-LangGraph (`src/graph.py`) עם `InMemorySaver` ו-`interrupt`.
  * הוספת גרף לולאת מודל–כלים (`src/model_loop_graph.py`: `llm_call` ↔ `tool_node`) ובדיקות ייעודיות (`tests/test_model_loop.py`).
  * נעילת גרסת `langgraph==1.2.25` ב-`requirements.txt`.
  * **45 בדיקות אוטומטיות עוברות (`pytest -v`)** בסביבה נקייה וללא מפתח API (42 בדיקות מקוריות + 3 בדיקות חדשות ללולאת המודל–כלים).
  * עדכון מחברת ה-Colab להרצת גרף ה-LangGraph במצב `mock` כברירת מחדל ובמצב `gemini-3.8-flash` (`DEFAULT_GEMINI_MODEL`) כאשר מוגדר `GEMINI_API_KEY` ב-Colab Secrets, כולל מעבר מבוקר ל-`mock_fallback` בעת חריגת מכסה.
* **מגבלות וסיכונים ידועים:**
  * במסלול החינמי של Gemini קיימת מגבלת קצב ומכסה יומית (`20` בקשות ביום ל-`gemini-3.8-flash`), העלולה להפעיל `mock_fallback` בהרצות רצופות.
  * פעולת הכתיבה `submitApplication` חסומה תמיד עד לאישור משתמש מפורש.
* **הצעדים הבאים (אבן דרך 3):**
  * הרחבת אינטגרציית הכלים והערכת ביצועים שיטתית על תרחישי קצה ואישור אנושי בגרף המלא.

</div>
