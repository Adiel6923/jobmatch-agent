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
    llm_call -->|write tool_call| await_approval[await_approval<br/>interrupt]
    llm_call -->|read / calc tool_calls| tool_node[tool_node<br/>4 JobMatch tools]
    llm_call -->|budget exhausted| stopped_budget[stopped_budget]
    llm_call -->|final answer| END([END])
    await_approval -->|APPROVED| tool_node
    await_approval -->|REJECTED| END
    tool_node -->|budget exhausted| stopped_budget
    tool_node -->|continue| llm_call
    stopped_budget --> END
```

</div>

<div dir="rtl">

---

## 2. השוואה למימוש משיעור 4 (`src/state_machine.py` מול `src/graph.py`)

בהמרה ממכונת המצבים בפייתון רגיל (`src/state_machine.py`) לגרף `StateGraph` ב-LangGraph (`src/graph.py`) נשמרה אותה לוגיקת החלטה (`classify`, `make_plan`, `execute`, `respond` ומפות המעברים שתואמות לטבלת `TRANSITIONS`, כפי שמוכח בבדיקה האוטומטית). **מה שהתפשט:** ניהול הלולאה, שמירת נקודות העצירה (`InMemorySaver` לפי `thread_id`), הפקת העקבות (`stream_mode="updates"`) ומיזוג רשימות מצטברות (`user_texts`, `results`, `done_calls`, `trace`) עברו למסגרת באמצעות Reducers (`operator.add`). **מה שהסתבך:** נדרשה הקפדה על עדכונים חלקיים בלבד (החזרת פריטים חדשים בלבד לשדות עם Reducer למניעת כפילויות), סריאליזציה של התוכנית למילונים רגילים עבור ה-checkpointer, והפרדה מוחלטת בין פעולת הכתיבה (`submitApplication`) לבין צומת ה-`interrupt()`, מכיוון שבחידוש מ-`interrupt` הצומת מורץ מחדש מההתחלה.

| היבט | אבן דרך 1 (לולאה ידנית) | אבן דרך 2 (תזמור ב-LangGraph) |
| :--- | :--- | :--- |
| **ניהול מצב (State)** | אובייקט מצב מנוהל ידנית בלולאה | `StateGraph` עם `TypedDict` ו-Reducers מצטברים (`operator.add`) |
| **זיכרון ושחזור (Checkpointing)** | שמירה ידנית של היסטוריה | `InMemorySaver` מובנה עם `thread_id` לבידוד שיחות |
| **אישור אנושי (HITL)** | עצירה מותנית בקוד הסוכן | צומתי `interrupt()` ייעודיים (`ask_user`, `await_approval`) וחידוש ב-`Command(resume=...)` בשני הגרפים |
| **כשלים, תקציב ולולאות** | טיפול מקומי בחריגות ומונה צעדים | צומתי עצירה מפורשים (`failed`, `stopped_budget`, `stopped_loop`), אכיפת תקציב גם בקריאות מרובות והחזרת שגיאת כלי למודל כנתון |
| **עקבות (Traces)** | לוג צעדים בסיסי | 5 קובצי JSON מובנים ומשוחזרים בפקודה אחת |

---

## 3. עקבות הרצה (Traces)

הפקת כל 5 העקבות מתבצעת בפקודה אחת (עם בידוד מלא של היסטוריית המועמדויות לכל תרחיש):

</div>

<div dir="ltr">

```bash
python -m src.generate_m2_traces
```

</div>

<div dir="rtl">

* `docs/traces/m2_trace_success.json` – מסלול תקין מקצה לקצה כולל אישור משתמש (`DONE`).
* `docs/traces/m2_trace_missing_info.json` – זיהוי מידע חסר, עצירה ב-`ask_user`, השלמת פרטים, אישור והשלמה (`DONE`).
* `docs/traces/m2_trace_transient_failure.json` – שני כשלים זמניים (`STEP_RETRY`), התאוששות והשלמה (`DONE`).
* `docs/traces/m2_trace_budget_exhausted.json` – עצירה מבוקרת ב-`stopped_budget` במיצוי תקציב הצעדים (`STOPPED_BUDGET`).
* `docs/traces/m2_trace_checkpointer_threads.json` – בידוד ושמירת מצב בין `thread_id` שונים באמצעות `InMemorySaver`.

---

## 4. דוח התקדמות

### 4.1 מה הושלם ביחס למפרט שאושר
* **אבן דרך 1 (יסודות וכלים):** כל 4 הכלים שאושרו בהצעה מומשו עם חוזי Pydantic, הפרדה בין כשל זמני לקבוע, `timeout` וניסיונות חוזרים, בדיקות יחידה וניסוי השוואת הקשר.
* **אבן דרך 2 (תזמור ב-LangGraph):** בניית `StateGraph` (`src/graph.py`) עם `TypedDict` ו-Reducers, צמתים מופרדים, קשתות מותנות, תקציב צעדים, עצירה אמיתית ב-`interrupt()` וחידוש ב-`Command(resume=...)`, הפרדת שיחות ב-`InMemorySaver`, וגרף לולאת מודל–כלים (`src/model_loop_graph.py`) הכולל גם הוא שער אישור `await_approval` לפני כתיבה ואכיפת תקציב צעדים גם בקריאות מרובות בבת אחת. סה"כ **47 בדיקות אוטומטיות עוברות (`pytest -v`)** בסביבה נקייה וללא מפתח API, עם נעילת `langgraph==1.2.25` ו-5 קובצי עקבות תקינים.

### 4.2 מה השתנה בעקבות המשוב והבדיקה של אבן דרך 1
* **ציון מזהה Commit בהגשה:** בעקבות הערת המשוב על אי-ציון מזהה Commit באבן דרך 1, הגשה זו באתר הקורס כוללת במפורש את הקישור למאגר ואת מזהה ה-Commit הסופי (`Commit SHA`).
* **אכיפת כלים ובטיחות:** הוחמרו מנגנון ה-`timeout`, הגבלת קריאת קבצים לתיקיית `data/` בלבד, ושער אישור דו-שלבי נאכף בקוד לפני `submitApplication` (בשני הגרפים).
* **תיקון השוואת הקשר ומודל אחיד:** אוחד קריטריון הנכונות ב-`src/context_comparison.py`, אוחד שם המודל ל-`gemini-3.8-flash` (`DEFAULT_GEMINI_MODEL`) עם טיפול במכסה ומעבר מבוקר ל-`mock_fallback`, ותוקנה התאמת שמות ערים אנגלית ↔ עברית בחיפוש המשרות (`Tel Aviv` ↔ `תל אביב`).

### 4.3 תוכנית לשיעורים 6–9
* **אחזור מידע (שיעור 6):** הוספת רכיב אחזור (RAG / Agentic RAG מוגבל בסבבים) על מאגר משרות ונהלי גיוס, כולל סינון עדכניות (משרות שפג תוקפן), ציטוט מזהה משרה `[JOB-ID]` ועצירה מבוקרת ב-`NO_EVIDENCE` כשאין ראיה במקום ניחוש.
* **ריבוי סוכנים (שיעור 7):** בשלב זה **אין הצדקה** לפיצול למערכת רבת-סוכנים, שכן התזמור החד-סוכני ב-LangGraph מטפל בכל הזרימה בצורה צפויה וברורה; פיצול יישקל רק אם אחזור המסמכים ידרוש סוכן חיפוש ייעודי.
* **הערכה ופריסה (שיעורים 8–9):** בניית סט בדיקות הערכה (15–20 תרחישי גולד כולל שאלות ללא ראיה), מדידת `hit@k` ודיוק התאמה, והכנת ממשק הדגמה להצגה הסופית.

### 4.4 סיכונים ומדד הצלחה מדיד ומעודכן
* **סיכונים:** (1) מגבלות מכסה של המסלול החינמי ב-Gemini (`429 RESOURCE_EXHAUSTED`, 20 בקשות ביום ל-`gemini-3.8-flash`) — מופחת ע"י מצב `mock` כברירת מחדל ומעבר מבוקר ל-`mock_fallback`; (2) התנגשות גרסאות בסביבת Colab נקייה — מופחת ע"י נעילת גרסאות ב-`requirements.txt`; (3) המלצה על משרה שפג תוקפה — יטופל בשיעור 6 דרך סינון עדכניות.
* **מדד הצלחה מדיד ומעודכן:**
  * **100% מעבר בדיקות אוטומטיות:** `47/47` בדיקות `pytest` עוברות ללא מפתח API.
  * **0 הפרות בטיחות בכתיבה:** 0 הגשות מועמדות (`submitApplication`) ללא `Command(resume=True)` מפורש או עם ציון התאמה נמוך מ-70.
  * **100% שחזור עקבות:** `5/5` קובצי `m2_trace_*.json` משוחזרים בפקודה אחת ומסתיימים בסטטוס הצפוי (`DONE` / `STOPPED_BUDGET` / בידוד `threads`).
  * **שחזור מלא ב-Colab:** הרצת `Restart session and run all` נקייה עוברת ללא שגיאות מקצה לקצה.

### 4.5 טבלת סטטוס כלים (מול ההצעה שאושרה)

| כלי | תפקיד | סטטוס | הערות |
| :--- | :--- | :--- | :--- |
| `parseResume` | חילוץ כישורים, שנות ניסיון והשכלה מקובץ קו"ח | **מומש** | תומך בקובצי `.txt`/`.md` סינתטיים מתוך `data/` בלבד |
| `searchJobs` | חיפוש משרות לפי תפקיד ואזור | **מומש (מאגר מדומה)** | עובד מול `data/jobs_db.json` כולל התאמת ערים עברית/אנגלית והזרקת כשל זמני |
| `calculateMatchScore` | חישוב ציון התאמה דטרמיניסטי (0–100) | **מומש** | מחזיר ציון ופער כישורים באופן דטרמיניסטי |
| `submitApplication` | הגשת מועמדות למשרה | **מומש (קובץ דמה מקומי)** | פעולת כתיבה מאחורי שער `interrupt()` + אכיפת ציון ≥ 70 |

### 4.6 טבלת תרומת בני הזוג

| שם הסטודנט | תחומי אחריות ורכיבים שפותחו באבן דרך 2 |
| :--- | :--- |
| **עדיאל חמו** | מימוש מכונת המצבים (`src/state_machine.py`), הגדרת ה-`StateGraph` וה-Reducers ב-`src/graph.py`, בניית לולאת המודל–כלים עם שער אישור ותקציב (`src/model_loop_graph.py`) ושילוב 4 הכלים. |
| **דרור יוגב** | כתיבת מערך הבדיקות ל-4 המסלולים, לולאת המודל–כלים והפרדת `thread_id` (`tests/test_graph.py`, `tests/test_model_loop.py`), סקריפט העקבות (`src/generate_m2_traces.py`), עדכון מחברת Colab ודוח ההתקדמות (`docs/milestone2.md`, `docs/ai_usage.md`). |

*(שני בני הזוג עברו יחד על כלל הקוד, הריצו את הבדיקות ב-Colab, ומכירים את כל החלטות התכנון.)*

</div>
