# PROJECT_STATE.md

Last updated: 2026-12-27

## 1. Branch Baseline & Rollback Tag
- **Active branch:** `chore/agent-setup` (pushed to `origin/chore/agent-setup`)
- **Current HEAD:** `aba8d60` — `initial AGENTS.md`
- **Rollback tag:** `pre-antigravity` → `0811fc7` (`Added Dev Container Folder`), matching `main` and `origin/main`
- **Repo history in this checkout:** 3 commits total (`cdfe954`, `0811fc7`, `aba8d60`); full dev history resides in the separate private repo `PanojaLite-dev`.
- **Environment note:** Local `config/secret.key` and `config/secrets.json` are absent, `.streamlit/secrets.toml` is empty (0 bytes), and `python.exe` is currently inaccessible in the sandboxed shell.

## 2. Prior Work Summary: `PanojaLite-dev` PRs #13–#20 (F012–F014)
- **PRs #13–#15 (F012):** External PostgreSQL (Neon) migration and secret-handling scripts.
- **PR #16 (F013):** SQLite-to-PostgreSQL refactor (marked not yet validated in commit history).
- **PRs #17–#20 (F014):** `environment.yml`, relative logo path, secret-key retrieval, and `requirements.txt` updates for Streamlit Cloud.
- **Still open in `docu/kanban_board.txt`:** `F015` (Final Production Data Refresh) and `F016` (Final Go-Live Deployment to Production).

## 3. Audit Defect List
### High / Functional Bugs
1. `libraries/lib_db.py` — `insert_dataframe_to_db()` uses `engine.connect()` without committing (`df.to_sql` silently rolls back in SQLAlchemy 2.x; use `engine.begin()` or commit).
2. `libraries/lib_excel.py` — `process_positions(..., 'lloyds')` returns an extra `Transaction_Date` column that does not match `positions`.
3. `streamlit/streamlit_app.py` — `st.error`/`st.stop` runs before `st.set_page_config` on DB failure.
4. `streamlit/streamlit_app.py` — ingestion freshness badges check `month` without `year` (stale prior-year entries show green).
5. `scripts/data_ingestion_script.py` — ingestion clears `get_recent_asset_data` cache only, not `get_asset_history` or `get_asset_order`.

### Medium / Crash & Safety Risks
6. `libraries/lib_streamlit.py` — `calculate_summary_metrics()` indexes `annual_pivot[annual_month]` directly (`KeyError` if filtered data lacks that 12-months-ago period).
7. `libraries/lib_streamlit.py` — `prepare_asset_data_mortgage()` fails when house (`14`) and mortgage (`19`) rows are both absent after filtering.
8. `libraries/lib_streamlit.py` — `render_monthly_net_worth_waterfall()` calls `.iloc[0]` without an empty-DF guard and skips `fill_missing_asset_values`.
9. `libraries/lib_streamlit.py` — `prepare_asset_data_currency_conversion()` calls ExchangeRate-API even for `EUR`-only views.
10. `libraries/lib_config.py` — `load_secrets()` calls `json.loads(decrypted_data)` without guarding `None` when the encryption key is missing.
11. `libraries/lib_api.py` & `scripts/data_ingestion_script.py` — `SettingWithCopyWarning` slice assignments; `requests.get()` calls have no `timeout=`.
12. `scripts/seed_database.py` — defaults to `TARGET_ENV = 'prod'`.

### Low / Hygiene, Encoding & Legacy Debt
13. `streamlit/streamlit_app.py` — dead `'N/A'` check on annual change metrics; `NaN` `change_percent` renders as red `nan%`.
14. `config/config.py` — missing `)` in `"Allianz Pension (Sara"`.
15. `postgres/initial_WM_dim_assets.csv` — row 19 uses `EUR` instead of `EURO`/`STERLING` (covered by `currency_map` fallback).
16. `docu/table_definitions.txt` — SQLite DDL uses Postgres `SERIAL PRIMARY KEY`.
17. `requirements.txt` & `config/panoja_env.yml` — UTF-16 LE with BOM encoding (treated as binary by Git); `panoja_env.yml` is out of sync and has a hardcoded Windows prefix.
18. `config/__pycache__/*.pyc` — tracked in Git despite `.gitignore`.
19. `libraries/lib_test.py` — broken scratch file (`from Libraries.lib_excel`, capital `L`) with stub `function_name`.
20. `libraries/lib_excel.py` — legacy `generate_acc_*` / `generate_car_*` reference `'Files'`, `'Config'`, and missing `cards.csv`.
21. Unused legacy code/files (`process_positions_old`, Altair/Seaborn charts & `run_tests` in `lib_streamlit.py`, SQLite/MySQL code in `lib_db.py`, `update_secrets.py`, `config/secrets_old.json.encrypted`), minimal 2-line `README.md`, and no automated tests, linters, or CI.
22. Data exposure note: `kanban_board.txt` targets a public deployment repo, while `data_ingestion_script.py` contains Indexa account IDs, `files/` holds raw exports, and `postgres/` holds historical balances.

## 4. Rework Deferred to Tomorrow
- Fill in verified summaries for `PanojaLite-dev` PRs #13–#20 (including `F013`) if needed for record-keeping.
- Fix the high-priority functional bugs first (`insert_dataframe_to_db` commit, Lloyds extra column, `set_page_config` ordering, freshness year check, cache invalidation).
- Address medium crash/safety risks (safe `annual_month` lookup, mortgage empty guard, waterfall empty guard + fill, EUR short-circuit, `load_secrets` `None` guard, `requests` timeouts, `seed_database.py` default env → `'dev'`).
- Clean up repo hygiene as approved (convert `requirements.txt` to UTF-8, untrack `config/__pycache__/*.pyc`, fix `config.py` typo, handle `lib_test.py` / legacy code).
- Restore local Python access + test/verification setup (`pytest` for pure functions under `tests/`) and decide on local dev secrets setup before running the app or tests.
- Complete open go-live items (`F015`, `F016`) only after fixes and explicit confirmation on `prod` writes.
