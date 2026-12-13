<div dir="rtl">

# JobMatch Agent – אבן דרך 1 ואבן דרך 2 (קורס סוכני AI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adiel6923/jobmatch-agent/blob/main/JobMatch_Agent_Milestone1.ipynb)

**המכללה האקדמית עמק יזרעאל | החוג למערכות מידע | תשפ"ז – סמסטר א' | מרצה: מר סאלח אבו שאהין**  
**מגישים:** עדיאל חמו, דרור יוגב

---

## סקירה
הסוכן **JobMatch Agent** הוא סוכן AI יחיד לאיתור משרות טכנולוגיות מתאימות, חישוב ציון התאמה דטרמיניסטי והגשת מועמדות מבוקרת (לקובץ דמה מקומי).
- **באבן דרך 1** נבנתה תשתית הכלים (חוזי Pydantic, הרשאות, `timeout`, `retry`), ניהול המצב וההקשר ולולאת סוכן ידנית.
- **באבן דרך 2** עבר התזמור ל-**LangGraph** (`StateGraph` + `InMemorySaver` checkpointer):
  - **גרף מכונת מצבים (`src/graph.py`)** עם צומתי `interrupt()` מובנים (`ask_user`, `await_approval`) וצומתי עצירה מפורשים (`failed`, `stopped_budget`, `stopped_loop`).
  - **גרף לולאת מודל–כלים (`src/model_loop_graph.py`)** המממש לולאת `llm_call` ↔ `tool_node` עם **שער אישור אנושי נאכף בקוד (`await_approval` עם `interrupt()`) לפני כלי כתיבה (`submitApplication`)**, אכיפת תקציב צעדים גם כשמגיעות כמה קריאות כלים בבת אחת, החזרת שגיאות כלים כנתונים אל המודל, הרצה ב-`mock` כברירת מחדל והרצה עם `gemini-3.8-flash` (כולל מעבר מבוקר ל-`mock_fallback` בעת חריגת מכסה).

כל הנתונים במאגר הם **נתונים סינתטיים בלבד** (50 משרות ו-5 קורות חיים לדוגמה), ללא מידע אישי אמיתי (PII) וללא מפתחות API בקוד.

---

## מבנה המאגר

</div>

<div dir="ltr">

```text
jobmatch-agent/
├── README.md                              # הוראות התקנה, הרצה וקישור ל-Colab
├── requirements.txt                       # תלויות עם גרסאות מדויקות (כולל langgraph==1.2.25)
├── pytest.ini                             # הגדרות pytest (הרצה מתיקיית השורש)
├── JobMatch_Agent_Milestone1.ipynb        # מחברת Colab מעודכנת לאבן דרך 2 (4 תאים)
├── data/
│   ├── jobs_db.json                       # מאגר 50 משרות סינתטיות
│   └── synthetic_resumes/                 # קובצי קורות חיים סינתטיים (כולל resume_backend_tlv.txt)
├── src/
│   ├── schemas.py                         # חוזי Pydantic לכלים, פלט מובנה ושגיאות
│   ├── tools.py                           # 4 הכלים + אימות, הרשאות, timeout ו-retry
│   ├── state.py                           # סכמת מצב, הפרדת שיחות, זיכרון ובניית הקשר
│   ├── llm_client.py                      # מודל מדומה (ברירת מחדל) + Gemini (gemini-3.8-flash)
│   ├── agent.py                           # לולאת הסוכן מאבן דרך 1
│   ├── state_machine.py                   # מכונת המצבים (שיעור 4) + התאמת ערים עברית/אנגלית
│   ├── graph.py                           # גרף מכונת המצבים ב-LangGraph (StateGraph + InMemorySaver)
│   ├── model_loop_graph.py                # גרף לולאת מודל-כלים עם שער אישור interrupt ותקציב צעדים
│   ├── generate_traces.py                 # הפקת קובצי העקבות של אבן דרך 1
│   ├── generate_m2_traces.py              # הפקת 5 קובצי העקבות של אבן דרך 2 (עם בידוד לכל תרחיש)
│   └── context_comparison.py              # השוואת הקשר מלא מול הקשר מצומצם (אבן דרך 1)
├── tests/
│   ├── test_tools.py                      # בדיקות לכלים (תקין, שגוי, כשל זמני, timeout והרשאות)
│   ├── test_state.py                      # בדיקות מצב, הפרדת שיחות, זיכרון והשוואת הקשר
│   ├── test_agent.py                      # בדיקות ללולאת הסוכן (אבן דרך 1)
│   ├── test_graph.py                      # בדיקות גרף LangGraph, interrupt, checkpointer ותקציב
│   └── test_model_loop.py                 # 5 בדיקות ללולאת המודל-כלים (כולל שער אישור ותקציב בקריאות מרובות)
└── docs/
    ├── milestone1.md                      # מסמך תיעוד אבן דרך 1
    ├── milestone2.md                      # מסמך תיעוד אבן דרך 2 (תרשימי Mermaid, השוואה לשיעור 4 ודוח התקדמות)
    ├── ai_usage.md                        # נספח שימוש ב-AI (אבן דרך 1 ואבן דרך 2)
    └── traces/
        ├── trace_success.json                 # עקבות אבן דרך 1
        ├── trace_transient_failure.json
        ├── trace_transient_recovered.json
        ├── m2_trace_success.json              # אבן דרך 2: מסלול תקין מקצה לקצה (DONE)
        ├── m2_trace_missing_info.json         # אבן דרך 2: מידע חסר ועצירה ב-ask_user (DONE)
        ├── m2_trace_transient_failure.json    # אבן דרך 2: כשל זמני וניסיון חוזר (DONE)
        ├── m2_trace_budget_exhausted.json     # אבן דרך 2: עצירה מבוקרת במיצוי תקציב (STOPPED_BUDGET)
        └── m2_trace_checkpointer_threads.json # אבן דרך 2: בידוד threads ב-InMemorySaver
```

</div>

<div dir="rtl">

---

## התקנה והרצה

### 1. הרצה ב-Google Colab (סביבת הבדיקה הרשמית)
לחצו על כפתור **Open in Colab** בראש המסמך והריצו את כל התאים (`Runtime -> Restart session and run all`).
- **ברירת מחדל (ללא מפתח API):** המחברת רצה מקצה לקצה בעלות אפס — מתקינה תלויות, מריצה את כל **47 בדיקות ה-`pytest`**, מפיקה את 5 עקבות אבן דרך 2 ומציגה את תרשים ה-Mermaid, ומריצה את לולאת המודל–כלים ב-LangGraph במצב `mock`.
- **הרצה עם מודל אמיתי (אופציונלי):** הגדירו מפתח בשם `GEMINI_API_KEY` ב-**Colab Secrets** (אייקון המפתח בסרגל השמאלי) ואפשרו למחברת גישה אליו. תא 4 יריץ את לולאת `llm_call` ↔ `tool_node` מול `gemini-3.8-flash` (ניתן לשנות עם `GEMINI_MODEL`). בעת חריגת מכסה (`429 RESOURCE_EXHAUSTED`) או שגיאת רשת זמנית, הגרף עובר בצורה מבוקרת ל-`mock_fallback` בלי להפיל את ההרצה.
- כל 47 הבדיקות רצות תמיד במצב דטרמיניסטי ללא מפתח API וללא תלות בשירות חיצוני.

### 2. התקנה והרצה משורת הפקודה

</div>

<div dir="ltr">

```bash
git clone [https://github.com/Adiel6923/jobmatch-agent.git](https://github.com/Adiel6923/jobmatch-agent.git)
cd jobmatch-agent
pip install -r requirements.txt

# הרצת כל 47 הבדיקות בפקודה אחת (ללא מפתח API וללא שירות חיצוני)
pytest -v

# שחזור 5 קובצי העקבות של אבן דרך 2 ב-docs/traces
python -m src.generate_m2_traces
```

</div>

<div dir="rtl">

להרצה עם Gemini משורת הפקודה: הגדירו `export GEMINI_API_KEY=...` לפני ההרצה. אין לשמור מפתח API בקובצי המאגר.

</div>
