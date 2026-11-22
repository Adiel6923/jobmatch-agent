# JobMatch Agent – אבן דרך 1 (קורס סוכני AI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<GITHUB_USER>/<REPO_NAME>/blob/main/JobMatch_Agent_Milestone1.ipynb)

> **הערה למגישים לפני ההגשה:** החליפו את `<GITHUB_USER>/<REPO_NAME>` בקישור שלמעלה ובתא הראשון במחברת הקולאב בשם המשתמש ושם המאגר שלכם ב-GitHub.

**המכללה האקדמית עמק יזרעאל | החוג למערכות מידע | תשפ"ז – סמסטר א' | מרצה: מר סאלח אבו שאהין**  
**מגישים:** [שם סטודנט/ית 1 + ת"ז], [שם סטודנט/ית 2 + ת"ז]

---

## סקירה
**JobMatch Agent** הוא סוכן AI יחיד הפועל בלולאת ReAct מבוקרת (עד 6 צעדים) לאיתור משרות טכנולוגיות מתאימות, חישוב ציון התאמה דטרמיניסטי והגשת מועמדות מבוקרת. כל הנתונים במאגר הם **נתונים סינתטיים בלבד** (50 משרות ו-5 קורות חיים לדוגמה), ללא מידע אישי אמיתי (PII) וללא מפתחות API בקוד.

---

## מבנה המאגר
```text
jobmatch-agent/
├── README.md                          # הוראות התקנה, הרצה וקישור ל-Colab
├── requirements.txt                   # תלויות עם גרסאות מדויקות
├── JobMatch_Agent_Milestone1.ipynb    # מחברת Colab מרכזית להרצה ובדיקה
├── data/
│   ├── jobs_db.json                   # מאגר 50 משרות סינתטיות
│   └── synthetic_resumes/             # קובצי קורות חיים סינתטיים לבדיקה
├── src/
│   ├── schemas.py                     # חוזי Pydantic לכלים, פלט מובנה ושגיאות
│   ├── tools.py                       # 4 הכלים + אימותים, הרשאות, timeout ו-retry
│   ├── state.py                       # סכמת מצב, הפרדת שיחות, זיכרון ובניית הקשר
│   ├── llm_client.py                  # מודל מדומה (ברירת מחדל) + חיבור אופציונלי ל-Gemini
│   ├── agent.py                       # לולאת הסוכן עם תנאי עצירה ותיעוד עקבות
│   └── context_comparison.py          # השוואת הקשר מלא מול הקשר מצומצם
├── tests/
│   ├── test_tools.py                  # 13 בדיקות לכלים (תקין, שגוי, כשל זמני והרשאות)
│   ├── test_state.py                  # 3 בדיקות מצב, הפרדת שיחות, זיכרון והשוואת הקשר
│   └── test_agent.py                  # 4 בדיקות מקצה לקצה ללולאת הסוכן
└── docs/
    ├── milestone1.md                  # מסמך תיעוד (עד 2 עמודים)
    ├── ai_usage.md                    # נספח שימוש ב-AI
    └── traces/
        ├── trace_success.json         # עקבות הרצה תקינה
        └── trace_transient_failure.json # עקבות הרצה עם כשל זמני וניסיון חוזר
```

---

## התקנה והרצה (ב-Google Colab או מקומית)

### 1. הרצה ב-Google Colab (מומלץ)
לחצו על כפתור **Open in Colab** בראש המסמך והריצו את כל התאים (`Runtime -> Run all`).
- **ברירת מחדל (ללא מפתח API):** המחברת רצה מקצה לקצה עם `MockLLMClient` (מסומן במפורש כמדומה) בעלות אפס.
- **הרצה עם מודל אמיתי (אופציונלי):** הגדירו מפתח בשם `GEMINI_API_KEY` ב-**Colab Secrets** (אייקון המפתח בסרגל השמאלי) והמחברת תתחבר אוטומטית ל-Gemini.

### 2. התקנה והרצה משורת הפקודה
```bash
git clone https://github.com/<GITHUB_USER>/<REPO_NAME>.git
cd <REPO_NAME>
pip install -r requirements.txt

# הרצת כל הבדיקות בפקודה אחת (ללא מפתח API וללא שירות חיצוני)
pytest -v

# הרצת השוואת הקשר מלא מול מצומצם
python -m src.context_comparison
```
