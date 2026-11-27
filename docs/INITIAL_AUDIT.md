# Initial Audit: Automated_Dashboard_App

Repo: https://github.com/Badr2211/Automated_Dashboard_App (public, shallow clone, latest commit: e9917da "Update README.md")
Scope: audit only. No existing file was modified. The audit was done on a fresh shallow clone. The app was not executed (see "Not verified").

## 1. Current architecture

```
src/
  streamlit.py          single-page Streamlit app (131 lines): sidebar + 3 views
  helper/
    config.py           pydantic-settings Settings (GOOGLE_API_KEY, FILE_ALLOWED_TYPES)
    fun.py              ~200 lines: loading, EDA helpers, plots, Gemini button glue
  controllers/          BaseController, DataController (file ext check), ProjectController (path join)
  models/
    gemini_model.py     generate_text(image, prompt) via google-generativeai
    WA_Fn-UseC_-Telco-Customer-Churn.csv   default demo dataset (~970 KB)
    enums/ResponseSignals.py
  assets/, veiws/       empty placeholders ("veiws" is a typo, its init is named __ini__.py)
  requirements.txt, .env
Untitled video - Made with Clipchamp.mp4    15 MB demo video in repo root
```

Execution flow: `streamlit run streamlit.py` -> sidebar uploader -> `load_data()` (default Telco churn CSV if nothing uploaded) -> user picks a target column and a view:
1. Summary: sample row, per-feature insight table, describe(), groupby + pivot heatmap.
2. General EDA: target distribution (bar/pie or KDE/box). Correlation map and pair plot are commented out.
3. Interactive dashboard: Plotly scatter, seaborn histogram and boxplot. "Analysis" buttons save the matplotlib figure to PNG and send it to Gemini for a description.

## 2. Existing functionality

- CSV and Excel upload, default churn dataset.
- Basic stats, per-feature null/unique counts, groupby/pivot.
- Target analysis, scatter/hist/box dashboard.
- Gemini image-based chart explanation (hist and box only).

## 3. Reusable code

- Streamlit layout, navigation, and the three views (keep as the UI shell, as required).
- `num()`, `cat()`, `group()`, `eda_target()`, `feature_insight()` after fixes (logic is simple and worth moving into an analysis module).
- `Settings` pattern (pydantic-settings) for config, after fixing it.
- Churn dataset as a test fixture.
- The controller/model folder split is a reasonable starting point for a service layer.

## 4. Problems and risks

### Security (highest priority)
1. **`src/.env` is committed to a public repo** (it is tracked in the latest commit). It has a GOOGLE_API_KEY line whose value is only 2 characters long, so it looks like an empty placeholder (value not reproduced here). So no live key appears to be exposed in the current commit, but the pattern is dangerous: the next real key put there gets published. Check older commits and your Google AI Studio keys to be sure none was ever committed, and rotate any that was. `.gitignore` contains only `.env`, but the file was committed before or despite it.
2. `__pycache__/*.pyc` files (14) are committed. Add them to .gitignore and untrack.
3. README tells users to put a key in a file inside the repo. Replace with `.env.example` plus Streamlit secrets or environment variables.
4. No upload limits beyond Streamlit's default (README says 200 MB). Large files and malformed files are not handled.
5. Planned SQL feature needs a read-only, allow-listed design from day one (see section 6).

### Bugs
- `fun.py` `load_data`: `json` and `sqlite3` are never imported; the `txt` and `db` branches use an undefined `file_path`; `SELECT * FROM ;` is invalid SQL. JSON, TXT, and DB loading all crash. The `.json` branch uses `json.load` on an upload object and does not return a DataFrame.
- `DataController.validate_uploaded_file` returns `(False, "")` or `''`, the result is ignored, and `file.split('.')` is case-sensitive.
- `config.py`: `class confg` (typo) means pydantic never reads `.env` from there; it only works because `gemini_model.py` calls `load_dotenv()`. `FILE_ALLOWED_TYPES: list` parsed from env as JSON is fragile. `GOOGLE_API_KEY: str` is required, so the whole app, including non-AI views, fails to start without a key.
- `gemini_model.py` uses the model `gemini-pro-vision`, which Google has retired, so the Gemini feature is most likely broken. Needs verification against current model names before any rewrite. It also configures the SDK at import time.
- `feature_insight()` casts the whole DataFrame to `str` first, so the correlation branch can never run (dtypes are all object); "Corr with target" is always None.
- `clean()` is never called, mutates the input, uses `dropna()` without assignment (no effect), and `drop_duplicates` result is discarded.
- `st.dataframe(df.sample())` shows 1 row. `drawpivot` assumes exactly two group keys and uses `pcolor` with fragile label handling. `group()` fails when g1 == g2 options are empty or the value column is a string.
- Set-based selectboxes (`set(num_f)`) give unstable ordering across reruns.
- Several `print()` calls as logging; matplotlib figures are never closed (memory growth in long sessions).
- `describe_img` saves into `assets/files/` using the feature name as a filename (collisions, path from user data, no cleanup).
- Target column default is the last column but any column type is allowed, so target analysis can break on high-cardinality or ID columns.
- `load_data` runs on every rerun with no caching (`st.cache_data` missing).

### Technical debt
- Zero tests, no CI, no type hints, no README sections for dev setup.
- `from helper import *` and circular-ish imports between `helper` and `controllers`.
- UI, data logic, and AI call are mixed in `fun.py`.
- 15 MB video and a 1 MB CSV in git; images hot-linked from bing.com and a stock-photo site (can break, licensing unclear).
- Typo'd folder names (`veiws`, `__ini__.py`, `__init___.py`).
- README embeds a broken video link.

### Dependencies and compatibility
- `pandas==2.0.3`, `matplotlib==3.7.2`, `streamlit==1.34.0`, `plotly==5.9.0`, `seaborn==0.13.0`: all old; pandas 2.0.3 and matplotlib 3.7.2 have no wheels for newer Python (3.12+), and `seaborn 0.13` expects newer pandas than 2.0.3 allows in some paths. Committed .pyc files show it was developed on Python 3.10/3.11, so target 3.10 to 3.12 and re-pin.
- `google-generativeai` and `langchain-google-genai` are unpinned. Google's older `google-generativeai` SDK is being superseded by `google-genai`; confirm current status before choosing.
- Missing for the new scope: openpyxl (Excel), scipy, numpy pin, sqlalchemy, langchain-core, langgraph, pytest, ruff.

## 5. Proposed target architecture

Principles from the brief: keep the dashboard, no microservices, no multi-agent in MVP, one LangGraph workflow, deterministic Python tools, no LLM-generated code execution, read-only SQL, low cost.

```
UI (Streamlit)  ->  Application services  ->  Deterministic analysis tools
                         |                         (pandas/numpy/scipy/plotly)
                         +-> LangGraph workflow (one graph, few nodes)
                         +-> LLM client (Gemini, behind an interface)
                         +-> Data connectors (file / SQL read-only)
```

Key design points:
- **Data layer**: a `DataSource` interface returning a pandas DataFrame plus a schema profile. Implementations for CSV, Excel, JSON, and SQL (SQLAlchemy).
- **SQL safety**: read-only DB user or `PRAGMA query_only` for SQLite, allow only a single SELECT statement (parse with sqlglot or similar, reject everything else), row/time limits, table allow-list, no string-built SQL from LLM output without validation.
- **Analysis tools (no LLM)**: profiling, missingness, distributions, correlations (SciPy), outliers (IQR/z-score), group comparisons, time trends, churn-style target analysis. Each returns structured results (JSON-serializable) and an optional Plotly figure.
- **LangGraph workflow (single graph)**: `classify_intent -> plan_tool_calls -> run_tools (fixed registry) -> summarize_in_plain_language`. The LLM only chooses from a registry of tools with validated arguments (function-calling style) and writes the explanation from the tool results. No `exec`/`eval`.
- **Proactive insights**: a deterministic scan over the profile (anomalies, strong correlations, segment gaps, missing data), ranked by a score; the LLM only rewrites the top N findings in business language. Works with no key at all.
- **Cost control**: cache profiles and results, send only the schema and aggregated stats to the LLM (never raw rows by default, which also helps privacy), cap tokens, use a cheap model, and degrade gracefully to non-AI output when no key or quota.
- **Config**: pydantic-settings, `.env.example`, Streamlit secrets; key optional.

## 6. Proposed project structure (existing paths kept working)

```
src/
  streamlit.py                 stays as entry point (thin), existing views preserved
  app/
    ui/                        existing views moved/wrapped, new Chat and Insights pages
    config.py
    data/        loaders.py (csv, excel, json), sql.py (read-only), profile.py
    analysis/    eda.py, stats.py, outliers.py, insights.py, charts.py
    ai/          llm.py (interface + Gemini), graph.py (LangGraph), tools.py (registry), prompts.py
    security/    sql_guard.py, upload_limits.py
tests/           unit + fixtures (churn CSV sample)
docs/            INITIAL_AUDIT.md, ARCHITECTURE.md
.env.example, pyproject.toml or requirements*.txt, .github/workflows/ci.yml
```

## 7. Dependency changes (proposal, versions to be verified when installing)

- Upgrade and pin: streamlit, pandas, numpy, plotly, matplotlib, seaborn (as one compatible set on Python 3.11).
- Add: scipy, openpyxl, sqlalchemy, sqlglot (SQL validation), langgraph, langchain-core, the Gemini LangChain integration, pytest, pytest-cov, ruff.
- Remove or keep optional: `google-generativeai` direct use once the LangChain wrapper is in place; `python-dotenv` only if still needed.
- Split `requirements.txt` into runtime and dev.

## 8. Testing strategy

- Unit tests for every analysis tool on the churn CSV and small synthetic frames (known correlations, planted outliers, missing values).
- Loader tests: each format, bad files, empty files, oversize files, odd encodings.
- SQL guard tests: block `DROP`, `UPDATE`, multiple statements, comments tricks, `ATTACH`, PRAGMA writes; confirm a read-only connection refuses writes.
- Graph tests with a fake LLM returning scripted tool calls; assert only registry tools can run and bad arguments are rejected.
- Streamlit smoke tests with `streamlit.testing.v1.AppTest` for existing views (guards backward compatibility).
- Secrets check in CI (e.g. gitleaks) and ruff.
- Golden test: current default dataset still renders all three existing views.

## 9. Roadmap (small, testable milestones)

0. **Security cleanup (before anything else)**: check history for real keys (rotate if any); untrack `src/.env` and `.pyc`; add `.env.example`; fix `.gitignore`. Optionally purge history (BFG/git filter-repo) since the repo is public.
1. **Baseline**: pin Python/deps, make the app start without a key, add smoke tests and CI. Fix `config.py`.
2. **Bug fixes with no UI change**: loader imports, `feature_insight`, `clean`, caching, figure closing.
3. **Data layer**: CSV/Excel/JSON loaders, schema profile, upload limits. Tests.
4. **Automated EDA**: deterministic profile report page (missing, types, distributions, correlations, outliers) in plain language, no LLM needed.
5. **SQL connector**: read-only, validated, table picker UI. Security tests first.
6. **Proactive Insights**: deterministic detectors plus ranking; optional LLM rewrite.
7. **LLM layer**: Gemini client behind an interface, replace retired model, key optional.
8. **Chat with your data**: single LangGraph workflow over the tool registry, conversation memory limited to a short window, source/evidence shown with each answer.
9. **Polish**: error messages for non-technical users, Arabic/English text option if wanted, docs, demo.

## Not verified

- The app was not run and no tests exist, so runtime behaviour (including whether Gemini calls fail) is inferred from the code and from the model name, not observed.
- Git history beyond the single visible commit was not inspected (shallow clone).
- Older history was not checked for real keys.
