# JobMatch Agent – אבן דרך 1 (קורס סוכני AI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adiel6923/jobmatch-agent/blob/main/JobMatch_Agent_Milestone1.ipynb)


**המכללה האקדמית עמק יזרעאל | החוג למערכות מידע | תשפ"ז – סמסטר א' | מרצה: מר סאלח אבו שאהין**  
**מגישים:** עדיאל חמו, דרור יוגב 

---

## סקירה
הסוכן **JobMatch Agent** הוא סוכן AI יחיד הפועל בלולאת ReAct מבוקרת (עד 6 הפעלות כלים בכל הרצה) לאיתור משרות טכנולוגיות מתאימות, חישוב ציון התאמה דטרמיניסטי והגשת מועמדות מבוקרת.
המודל (Gemini, או מודל מדומה כשאין מפתח) **מציע** את הפעולה הבאה; הקוד **מחליט** אם מותר לבצע אותה: אימות סכמה, הרשאות, שער אישור משתמש, מגבלת זמן, ניסיונות חוזרים ותקציב צעדים נאכפים כולם מחוץ למודל.
כל הנתונים במאגר הם **נתונים סינתטיים בלבד** (50 משרות ו-5 קורות חיים לדוגמה), ללא מידע אישי אמיתי (PII) וללא מפתחות API בקוד.

---

## מבנה המאגר
```text
jobmatch-agent/
├── README.md                          # הוראות התקנה, הרצה וקישור ל-Colab
├── requirements.txt                   # תלויות עם גרסאות מדויקות
├── pytest.ini                         # הגדרות pytest (הרצה מתיקיית השורש)
├── JobMatch_Agent_Milestone1.ipynb    # מחברת Colab: התקנה, בדיקות, הדגמה, עקבות והשוואה
├── data/
│   ├── jobs_db.json                   # מאגר 50 משרות סינתטיות
│   └── synthetic_resumes/             # קובצי קורות חיים סינתטיים לבדיקה
├── src/
│   ├── schemas.py                     # חוזי Pydantic לכלים, פלט מובנה ושגיאות
│   ├── tools.py                       # 4 הכלים + אימות, הרשאות, timeout ו-retry
│   ├── state.py                       # סכמת מצב, הפרדת שיחות, זיכרון ובניית הקשר
│   ├── llm_client.py                  # מודל מדומה (ברירת מחדל) + Gemini שמחליט על הפעולה הבאה
│   ├── agent.py                       # לולאת הסוכן, שומרי קוד ותנאי עצירה, תיעוד עקבות
│   ├── generate_traces.py             # שחזור קובצי העקבות ב-docs/traces בפקודה אחת
│   └── context_comparison.py          # השוואת הקשר מלא מול הקשר מצומצם
├── tests/
│   ├── test_tools.py                  # 18 בדיקות לכלים (תקין, שגוי, כשל זמני, timeout והרשאות)
│   ├── test_state.py                  # 4 בדיקות מצב, הפרדת שיחות, זיכרון והשוואת הקשר
│   └── test_agent.py                  # 9 בדיקות ללולאת הסוכן, כולל מסלול Gemini עם לקוח מדומה
└── docs/
    ├── milestone1.md                  # מסמך תיעוד (עד 2 עמודים)
    ├── ai_usage.md                    # נספח שימוש ב-AI
    └── traces/
        ├── trace_success.json         # הרצה תקינה: המלצה -> אישור משתמש -> הגשה (2 תורות)
        ├── trace_transient_failure.json   # כשל זמני שלא חלף: ניסיון + retry -> עצירה מבוקרת
        └── trace_transient_recovered.json # כשל זמני שחלף: ה-retry הצליח והריצה המשיכה
```

---

## התקנה והרצה

### 1. הרצה ב-Google Colab (סביבת הבדיקה הרשמית)
לחצו על כפתור **Open in Colab** בראש המסמך והריצו את כל התאים (`Runtime -> Run all`).
- **ברירת מחדל (ללא מפתח API):** המחברת רצה מקצה לקצה עם `MockLLMClient` (מסומן במפורש כמדומה), בעלות אפס.
- **הרצה עם מודל אמיתי (אופציונלי):** הגדירו מפתח בשם `GEMINI_API_KEY` ב-**Colab Secrets** (אייקון המפתח בסרגל השמאלי) ואפשרו למחברת גישה אליו. הדגמת הסוכן וההשוואה ירוצו עם Gemini, ובעקבות מסומן לכל צעד מי החליט עליו (`decided_by`). אפשר לבחור מודל אחר עם משתנה הסביבה `GEMINI_MODEL` (ברירת מחדל: `gemini-2.5-flash`).
- הבדיקות תמיד רצות עם מודל מדומה, בלי מפתח ובלי שירות חיצוני.

### 2. התקנה והרצה משורת הפקודה
```bash
git clone https://github.com/Adiel6923/jobmatch-agent.git
cd jobmatch-agent
pip install -r requirements.txt

# הרצת כל הבדיקות בפקודה אחת (ללא מפתח API וללא שירות חיצוני)
pytest -v

# שחזור קובצי העקבות ב-docs/traces (מודל מדומה; הוסיפו --real כדי להריץ עם Gemini)
python -m src.generate_traces

# השוואת הקשר מלא מול מצומצם (מודל מדומה; הוסיפו --real כדי להריץ עם Gemini)
python -m src.context_comparison
```

להרצה עם Gemini משורת הפקודה: `export GEMINI_API_KEY=...` לפני הפקודות. אין לשמור את המפתח בקובץ במאגר.
