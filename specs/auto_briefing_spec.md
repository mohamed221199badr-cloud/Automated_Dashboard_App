# Auto-Briefing Feature — Specification

## Goal
Generate a short Arabic briefing (4-5 sentences, max 150 words) that tells the
user what's interesting in their uploaded data.

## Function signature
    def generate_briefing(df: pd.DataFrame, llm_client=None) -> str:

## STRICT CONSTRAINTS
- Must NEVER raise an exception. Always return a string.
- Allowed imports ONLY: pandas, numpy, typing, logging, math.
- Do NOT add dependencies.
- Do NOT modify any file outside helper/auto_briefing.py and tests/test_auto_briefing.py.

## Behavior
1. If df is None or empty → return: "لم أتمكن من العثور على بيانات كافية. الرجاء رفع ملف يحتوي على صفوف."
2. If df has < 2 rows → return: "البيانات قليلة جداً لاستخلاص ملخص. رفع ملف أكبر سيساعدني."
3. Detect numeric columns. If none → return: "لم أجد أعمدة رقمية. تأكد أن الملف يحتوي على أرقام للتحليل."
4. For up to 3 numeric columns: compute sum, mean, and first-vs-last change %.
5. Detect anomaly: highest absolute z-score row where |z| > 2.5.
6. Build template Arabic string (4-5 sentences) mentioning numbers.
7. If llm_client provided: pass the template string as context to llm_client(prompt),
   wrap in try/except. If it fails or returns empty → fall back to template.
8. Always return a non-empty string.
