# AGENTS.md

## Overview
PanojaLite is a personal wealth-tracking Streamlit app backed by PostgreSQL (Neon) via SQLAlchemy.
It tracks 19 assets across cash accounts, investments, pensions, property/goods, and mortgage debt,
with owner filtering (`All`, `Carlos`, `Sara`, `Common`), optional net housing equity, and FX conversion (`EUR`, `GBP`, `USD`).

## Agent Rules
- **Conflict resolution:** Rules are cumulative. If this file contradicts a global rule, follow this file (downstream wins), except security rules (never commit secrets, never force-push). Print a short warning naming both files and the conflict.
- **Scope & edits:** Keep edits minimal and surgical. Do not touch files under "Do Not Edit Unless Requested" without explicit approval.
- **Verification:** Run `git status` and `git diff` (or show new file contents) after edits, and wait for approval before committing.

## Stack
- Python 3.11 (`.devcontainer/devcontainer.json`)
- UI & charts: `streamlit`, `streamlit-extras`, `plotly` (active), `altair`/`matplotlib`/`seaborn` (legacy/unused)
- Data & DB: `pandas`, `numpy`, `sqlalchemy`, `psycopg2-binary`, `openpyxl`, `xlrd`
- Secrets & HTTP: `cryptography` (Fernet), `requests`
- Dependencies: `requirements.txt` (pip, unpinned; note UTF-16 LE BOM encoding) and `config/panoja_env.yml` (out-of-date Conda export)

## Project Structure
- `streamlit/streamlit_app.py` — main entry point; 3 pages: `Summary Dashboard`, `Breakdown Dashboard`, `Data Ingestion`
- `libraries/lib_streamlit.py` — cached DB reads, transformation pipeline, KPI metrics, chart renderers
- `libraries/lib_db.py` — active Postgres helpers (`get_db_engine`, `insert_dataframe_to_db`); lower section has legacy SQLite/MySQL code
- `libraries/lib_config.py` — Fernet encryption/decryption for `config/secrets.json.encrypted`
- `libraries/lib_api.py` — Indexa Capital API and cached ExchangeRate-API client (24h TTL)
- `libraries/lib_excel.py` — active in-memory parsers (`process_positions`, `convert_excel_to_csv_in_memory`); lower section has legacy disk/`acc`/`car` code
- `scripts/data_ingestion_script.py` — static asset registry (`get_asset_info()`) and Streamlit ingestion forms
- `scripts/seed_database.py` — loads `postgres/initial_WM_*.csv` into Postgres (check `TARGET_ENV` before running; currently `'prod'`)
- `scripts/encrypt_decrypt_secrets.py`, `scripts/update_secrets_interactive.py` — interactive secrets CLIs
- `config/config.py` — `ASSET_LABELS`, `currency_map`, `mortgage_monthly_instalment`, `ACTIVE_DB_ENV`
- `docu/` — schema DDL (`table_definitions.txt`), notes, kanban board, chart list
- `files/` & `postgres/` — raw financial exports and initial seed CSVs (do not overwrite or reformat)

## Setup & Run Commands
- Install deps: `pip install -r requirements.txt`
- Run app locally: `streamlit run streamlit/streamlit_app.py`
- Run app (devcontainer flags): `streamlit run streamlit/streamlit_app.py --server.enableCORS false --server.enableXsrfProtection false`
- Default port: `8501` (dark theme + `runOnSave = true` in `.streamlit/config.toml`)
- Secrets CLI: `python scripts/encrypt_decrypt_secrets.py` or `python scripts/update_secrets_interactive.py`

## Tests, Linting & Verification
- No test suite, linter, formatter, or CI workflow is currently configured.
- Minimum verification after Python edits:
  - Syntax check: `python -m py_compile <changed_files>`
  - Check imports and data transforms without requiring live DB/API credentials (mock `get_db_engine` / `get_exchange_rates` if adding tests).
- If adding tests, put them under `tests/` using `pytest` and test pure functions first (`calculate_missing_months`, `prepare_asset_data_*`, `calculate_summary_metrics`, `process_positions`).

## Secrets & Database Safety
- NEVER commit `config/secret.key`, decrypted `config/secrets.json`, or populated `.streamlit/secrets.toml`.
- Key lookup order: `st.secrets["SECRET_KEY"]` → `config/secret.key`.
- DB env lookup order: `st.secrets["ACTIVE_DB_ENV"]` → `config.ACTIVE_DB_ENV` (defaults to `"dev"`).
- Do NOT run `scripts/seed_database.py` or write to `prod` without explicit user confirmation; verify `TARGET_ENV` first (`'prod'` is currently hardcoded).
- Do NOT print decrypted secret values, API tokens, or DB URLs in logs or output.

## Conventions & Known Gotchas
- Keep all repository paths lowercase (`libraries/`, `config/`, `files/`) so code works on both Windows and Linux.
- Modules in `streamlit/` and `scripts/` append `project_root` to `sys.path` to import `libraries.*` and `config.config`.
- Preserve `asset_id` stability (`1`–`19`); `prepare_asset_data_mortgage` hardcodes house `14`, mortgage `19`, and pseudo-asset `99`.
- `config.currency_map` maps DB values (`EURO`, `STERLING`, `US_DOLLAR`) to ISO codes (`EUR`, `GBP`, `USD`); note row 19 in `postgres/initial_WM_dim_assets.csv` already uses `EUR`.
- Active code in `lib_db.py` and `lib_excel.py` sits above the `NEW CODE` / `OLD CODE FROM PREVIOUS PROJECT` divider comments; leave legacy sections untouched unless cleaning them up intentionally.
- Known issues to keep in mind when touching related code:
  - `lib_db.insert_dataframe_to_db` uses `engine.connect()` without committing (SQLAlchemy 2.x rolls back unless `engine.begin()` or `commit()` is used).
  - `streamlit_app.py` calls `st.error`/`st.stop` before `st.set_page_config` on DB failure, and checks `month` without `year` for ingestion freshness.
  - `data_ingestion_script.py` clears `get_recent_asset_data` cache after ingestion, not `get_asset_history` / `get_asset_order`.
  - `lib_excel.process_positions(..., 'lloyds')` returns an extra `Transaction_Date` column.
  - `requirements.txt` and `config/panoja_env.yml` are UTF-16 LE with BOM; convert to UTF-8 if editing them.
  - `config/__pycache__/*.pyc` are tracked in Git despite `.gitignore`.
  - `libraries/lib_test.py` is a broken scratch file (capitalized `Libraries` import).

## Do Not Edit Unless Requested
- `files/*` (raw historical exports)
- `postgres/initial_WM_*.csv` (initial seed data)
- `config/secrets*.encrypted` (encrypted credentials)
