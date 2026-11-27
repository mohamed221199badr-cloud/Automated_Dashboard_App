# Automated Dashboard App

An interactive data-analysis app built with Streamlit. Upload a file (or connect a read-only SQL database) and get a
profile of your data, automatic charts, a ranked list of findings ("Proactive Insights") and a chat box that answers
questions with fixed, pre-written analysis tools. Gemini is optional: it only helps with wording, it never computes the numbers.

Demo video: [Untitled video - Made with Clipchamp.mp4](Untitled%20video%20-%20Made%20with%20Clipchamp.mp4)

## Key features

- **Inputs:** CSV, Excel (`.xlsx`, `.xls`), JSON, TXT, SQLite files, or a read-only SQL connection (SQLite, PostgreSQL, MySQL). Default sample: Telco customer churn.
- **Basic information, General EDA, Interactive Dashboard:** summary statistics, per-feature exploration, scatter, histogram, box plot, pivot tables.
- **Automated EDA Report:** data profile and what drives your chosen target column.
- **Proactive Insights:** statistical findings (segment gaps, correlations, outliers, missing values, duplicates, trends over time), each with its evidence. No AI guesses.
- **Chat with your data:** one LangGraph workflow over a fixed set of analysis tools. Works with keyword matching without any key; with a Google API key, Gemini understands freer wording. The model only picks a tool and its settings, the code computes the answer and shows how.
- **Safety:** SQL is read-only, uploads are validated, no AI-written code is ever run.

## Screenshots

Real screenshots of the app on the bundled Telco sample data (emoji in the sidebar show as boxes only because of the font in the headless browser that took them).

| Overview | Proactive Insights | Chat |
|---|---|---|
| ![Overview](docs/screenshots/01-overview.png) | ![Insights](docs/screenshots/02-proactive-insights.png) | ![Chat](docs/screenshots/03-chat.png) |

See [docs/screenshots/README.md](docs/screenshots/README.md) for how to add more.

## Architecture

```
src/
  streamlit.py        Entry point: page layout, navigation and the six pages
  app/                The logic (no Streamlit page code), what the tests mostly cover
    data/             loaders.py (upload -> DataFrame), profile.py, sql.py (read-only DB access)
    security/         upload_limits.py (type, size, empty file), sql_guard.py (SELECT-only check)
    analysis/         eda.py, insights.py, charts.py
    llm/              gemini.py, explain.py, base.py (client interface), errors.py (friendly error text)
    chat/             router.py (keyword or Gemini planner), tools.py (fixed analysis tools), graph.py (LangGraph workflow)
  helper/             config.py (settings from env/.env) and fun.py (older chart helpers used by the classic pages)
  controllers/        Small legacy helpers (paths, default-file check) used by helper/fun.py
  models/             Bundled sample dataset and the older "analyse this chart image" Gemini call
  assets/             Logo and generated chart files
  veiws/              Empty legacy folder (kept for now, see Known limitations)
tests/                pytest suite (data layer, EDA, insights, SQL guard, chat, LLM, repo hygiene)
docs/                 Audit and review notes, screenshots
```

How the parts talk: `streamlit.py` reads the settings from `helper/config.py`, loads data through `helper/fun.py` ->
`app/data/loaders.py`, then calls `app/analysis` and `app/chat` and draws the results. `app/llm` is only used when a key is set,
and every page works without it. Tests import `app/*` directly, so the logic can be checked without starting Streamlit.

## Setup

Requirements: Python 3.10 or 3.11 (the pinned pandas 2.0.3 does not support 3.12 or newer), git.

```bash
git clone https://github.com/mohamed221199badr-cloud/Automated_Dashboard_App.git
cd Automated_Dashboard_App
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r src/requirements.txt
cp .env.example src/.env           # then edit src/.env (optional, see below)
cd src
streamlit run streamlit.py
```

Open the address Streamlit prints (usually http://localhost:8501). It works right away with the sample data and no key.

### Getting a GOOGLE_API_KEY (optional)

1. Open https://aistudio.google.com/apikey and create a key.
2. Put it in `src/.env` as `GOOGLE_API_KEY=your-key`. Never commit this file (it is in `.gitignore`).
3. Restart the app. The Chat page then says "Wording by Gemini is ON". Only your question and the column names are sent to Gemini, never the rows.

On Streamlit Community Cloud, add the same name in the app's Secrets (top level, one line: `GOOGLE_API_KEY = "..."`) and reboot the app.

### Environment variables

Set them in `src/.env` or as real environment variables (real ones win). All are optional.

| Variable | Default | What it does |
|---|---|---|
| `GOOGLE_API_KEY` | empty | Turns on Gemini wording, "Explain in business language" and chart analysis. Example: `AIza...your-key` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model name. Must accept images for the chart "Analysis" buttons. Example: `gemini-3.5-flash-lite` |
| `FILE_MAX_SIZE` | `200` | Upload limit in MB. Example: `100` |
| `FILE_ALLOWED_TYPES` | csv, xlsx, xls, json | Only used by the legacy default-file check. The real upload types are fixed in `app/security/upload_limits.py` |
| `SQL_MAX_ROWS` | `100000` | Most rows one SQL load or query returns. Example: `50000` |
| `SQL_TIMEOUT_SECONDS` | `30` | Time limit for a SQL query. Example: `15` |

## Usage examples

- **Quick look at a sales export:** upload `sales.xlsx`, open *Proactive Insights*, read the High items first, open "Evidence" to see the numbers.
- **Ask in plain words** (Chat): `total revenue by region`, `top 5 product by units_sold`, `revenue by month`, `how many rows where region is North`, `correlation between ad_spend and revenue`, `missing values`, `what stands out?`
- **Find churn drivers:** keep the default data, choose `Churn` as Target Column, open *Automated EDA Report*.
- **Query a database:** open "Or connect to a SQL database", paste `sqlite:///path/to/file.db`, press Connect, pick a table or type a `SELECT`, press Load data.

## Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError` on start | Activate the virtual environment and run `pip install -r src/requirements.txt` again. |
| Install fails on pandas/numpy | Use Python 3.10 or 3.11. |
| "Running without AI (keyword matching)" | No key found. Set `GOOGLE_API_KEY` in `src/.env` (or Secrets when deployed) and restart/reboot. |
| "Google rejected the API key" | The key is wrong, disabled or not allowed for Gemini. Create a new one. |
| "Gemini free quota or rate limit was reached" | Wait a minute and retry. |
| "Could not read '<file>' as a .xlsx file" | The file is corrupted or password-protected. Re-save it from Excel. |
| ".xls files need the xlrd package" | Save the file as `.xlsx` and upload that. |
| "Unsupported file type" / "The file is empty" / "too large" | Use one of csv, xlsx, xls, json, txt, db, sqlite, sqlite3, under `FILE_MAX_SIZE` MB. |
| Database "Could not connect" | Check the URL. For PostgreSQL or MySQL install the driver (`psycopg2-binary` or `pymysql`). SQLite needs an existing file path. |
| First start takes about a minute | Normal. Libraries load once, results are cached afterwards. |

## Security notes

- **SQL is read-only:** only `SELECT` is allowed (parsed with sqlglot), SQLite opens in read-only mode, server databases get a read-only session, and row count and time are limited.
- **API key handling:** the key lives only in `src/.env` or in your host's Secrets. It is never logged or shown, and error messages never include it. `.env` is git-ignored.
- **Data sent to Gemini:** question text and column names only, not the rows. The older chart "Analysis" buttons send the chart image.
- **No code execution:** answers come from fixed tools; AI-written code is never run.
- **Limitations:** the database URL is kept in memory for the session only; use a database user that only has read rights. Uploaded files are processed in memory on the server running the app.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check src tests
```

The suite needs no network and no API key (Gemini is replaced by a test double). It takes about two minutes.

## Upgrading dependencies safely

All direct dependencies in `src/requirements.txt` are pinned to exact versions that the tests pass on. To upgrade:

1. Change one package (or a related group) in a new branch.
2. In a fresh virtual environment run `pip install -r requirements-dev.txt`, `pip check`, then `pytest -q`.
3. Start the app and click through all six pages, including a Chat question.
4. Only then merge. The deployed app installs `src/requirements.txt`, so a wrong pin breaks the live app.

`google-generativeai` is deprecated by Google; moving to its replacement SDK is a planned, separate change.

## Known limitations

- `controllers/`, parts of `helper/fun.py`, `models/` and the empty `veiws/` folder are older code that still works and is kept to avoid breaking behavior. Moving the page code out of `streamlit.py` into a `views/` package is a possible next step.
- Insights are rule-based heuristics: they can miss moderate patterns and over-rank a change in the last, partial month.
- Chat answers one analysis per question.
