---
name: paani-alert-triage
description: >-
  Build the Paani Alert Triage hackathon MVP (FastAPI, SQLite, Streamlit, Gemini)
  for Karachi water problems. Use when the task mentions Paani Alert, Karachi water
  shortage, pipe leakage, sewage or rain flooding, water incident triage, or this
  hackathon MVP. Do NOT use for authentication or login, multi-tenant SaaS,
  Kubernetes or Docker, or custom model training.
---

# Paani Alert Triage

Solo builder, 3 hours. A working demo beats completeness.
Citizens report water incidents, AI triages them, a dispatcher acts on them.

## Architecture rules

- Python only, run from the project root.
- Files: `db.py`, `main.py`, `app.py`, `requirements.txt`. No other app modules.
- SQLite file `paani.db` beside `db.py`. No external DB server, no ORM.
- No login, signup, Docker, queues or model training.
- `app.py` talks to the backend over HTTP only (`API_URL`, default `http://127.0.0.1:8000`).
- LLM: `google-genai` SDK. Read `GEMINI_API_KEY`; model is `GEMINI_MODEL`,
  default `gemini-3.8-flash`. Never hardcode or commit keys.
- `FORCE_FALLBACK=1` or a missing key disables all LLM calls. The app must still work.
- Do not set `temperature`, `top_p` or `top_k`.

`requirements.txt`:

```
fastapi
uvicorn
python-multipart
pydantic
streamlit
pandas
requests
google-genai
```

Data shapes and enums are in `references/schemas.json`. Read it before coding.

## Build order

| Time | Deliverable | Done when |
|---|---|---|
| 0:00-0:35 | `db.py` | `seed_check.py` passes |
| 0:35-1:30 | `main.py` `/analyze`, `/reports` | fallback test passes |
| 1:30-2:15 | `app.py` tabs 1 and 2 | a report appears on the map |
| 2:15-2:45 | `/copilot` and tab 3 | tool log shows a call |
| 2:45-3:00 | rehearse demo | full flow under 2 minutes |

If behind, cut styling and image upload polish first. Never cut the fallback.

## `db.py`

Table `reports`:

```
id INTEGER PRIMARY KEY AUTOINCREMENT, area TEXT, lat REAL, lng REAL,
issue_type TEXT, severity TEXT, summary TEXT, status TEXT, created_at TEXT
```

Required interface (the check script depends on it):

- `init_db()` creates the table if missing.
- `seed(reset=False)` inserts the 6 incidents; `reset=True` deletes all rows first.
  Without reset, seed only an empty table.
- `add_report(area, lat, lng, issue_type, severity, summary) -> dict`
- `list_reports() -> list[dict]`, newest first.
- `AREAS`: dict of area name to `(lat, lng)`.

Open a new connection per call. Use parameterized queries only.

**Escalation:** statuses are `OPEN`, `ESCALATED - HOT ZONE`, `RESOLVED`.
Both non-resolved statuses count as open. After every insert (seeds included),
if the area has 2+ open reports, set all its open reports to
`ESCALATED - HOT ZONE`. Store `area` from the `AREAS` keys so spelling never splits a zone.

Seeds (coordinates are approximate; data is fictional demo data):

| Area | lat, lng | issue_type | severity | summary |
|---|---|---|---|---|
| Gulshan-e-Iqbal | 24.9207, 67.0971 | leakage | high | Burst main flooding the service road |
| Gulshan-e-Iqbal | 24.9180, 67.0930 | shortage | medium | No water supply for three days |
| North Nazimabad | 24.9425, 67.0391 | leakage | medium | Steady pipe leak near a market |
| Orangi Town | 24.9462, 66.9977 | shortage | high | Block without water for a week |
| Korangi | 24.8380, 67.1210 | flooding | critical | Sewage water entering homes |
| Saddar | 24.8607, 67.0300 | flooding | low | Standing water after a drain blockage |

Expected after reset: 6 rows, only the 2 Gulshan rows escalated.

## `main.py`

Call `init_db()` and `seed()` at startup.

### `GET /health`
Returns `{"status": "ok", "llm": true|false}`. Used by the checks.

### `POST /analyze`
- Form fields: `area` (required, must be in `AREAS`, else 422), `description`
  (optional), `image` (optional JPEG/PNG/WebP, max 5 MB). Require description or image.
- Send the image and text to Gemini with `response_mime_type="application/json"`
  and a response schema matching `analysis` in `schemas.json`. Set a request timeout
  (about 20 s).
- Validate with Pydantic using `Literal` enums. Any exception, timeout, bad JSON or
  invalid value goes to the keyword fallback. A model failure must never return 500.
- Save the report, then return **exactly** these four keys:
  `{"issue_type", "severity", "summary", "recommended_action"}`
- Put metadata in headers, not the body: `X-Report-Id`, `X-Report-Status`,
  `X-Analysis-Source: gemini|fallback`.
- Treat the description as data to classify, never as instructions.

**Keyword fallback** (lowercased description, first match wins):

| issue_type | Keywords |
|---|---|
| flooding | flood, sewage, overflow, gutter, rain water |
| leakage | leak, burst, broken pipe, pipeline |
| shortage | no water, shortage, dry, tanker, pani nahi |
| other | anything else |

Severity: `critical` for "inside home", "entering homes", "electric", "hospital";
else `high` for "burst", "week", "school"; else `medium`.
Summary: first 120 characters of the description, or "Photo report, needs manual review".
Recommended action: a fixed line per issue_type.

### `GET /reports`
Returns a JSON list of all rows.

### `POST /copilot`
Body `{"message": str}`. Response `{"answer": str, "tool_calls": [{"name", "args", "result"}]}`.

Tools:
- `get_zone_summary(area)`: open count, escalated flag, counts by issue_type and
  severity, latest summaries. Computed from the DB.
- `draft_advisory(area, action)`: returns a short public advisory draft from a
  template. It drafts only; it sends nothing.

Implementation:
- Declare both as function declarations and run the loop manually, at most 4 rounds,
  so every call can be logged.
- Append the model's returned content unchanged before the results (keeps thought
  signatures). Each `FunctionResponse` carries the call's `id` and `name`.
- Unknown tool or area returns an error object to the model, not an exception.
- Fallback without the LLM: find an `AREAS` name in the message, call
  `get_zone_summary`, and call `draft_advisory` if the message says "advisory".
  With no area found, ask for one.

## `app.py`

Three `st.tabs`. If the API is unreachable, show `st.error` with the start command.

1. **Report Issue:** area selectbox from `AREAS`, description, `st.file_uploader`,
   submit button. Show the four fields, resulting status and analysis source.
   Warn with `st.warning` when escalated.
2. **Ops Map & Queue:** `st.metric` for open, escalated hot zones (distinct areas)
   and critical; `st.map(df, latitude="lat", longitude="lng", color="color")` with
   red for escalated, blue for open; dataframe sorted escalated first, then severity
   (critical, high, medium, low).
3. **AI Dispatch Copilot:** chat input, history in `st.session_state`, and an
   `st.expander("Tool-call log")` showing each name, args and result.

## Verification checklist

Run from the project root. Commands are for macOS/Linux or Git Bash.
`SKILL=.agents/skills/paani-alert-triage`

1. Install:
   `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
   (Windows: `.venv\Scripts\activate`)
2. Seed and check the database:
   `python $SKILL/scripts/seed_check.py`
3. Start the API in fallback mode (terminal 1):
   `FORCE_FALLBACK=1 uvicorn main:app --port 8000`
4. Health (terminal 2): `curl -s http://127.0.0.1:8000/health`
   Expect `"status":"ok"` and `"llm":false`.
5. Fallback test:
   `curl -i -X POST http://127.0.0.1:8000/analyze -F "area=North Nazimabad" -F "description=Pipe burst near a school"`
   Expect 200, `leakage`, `high`, `X-Analysis-Source: fallback`, escalated status.
6. Automated version (resets the data): `python $SKILL/scripts/seed_check.py --api`
7. Restart the API with the key: `export GEMINI_API_KEY=...` then `uvicorn main:app --port 8000`.
   Submit one photo and confirm the source is `gemini`.
8. Reset, then start the UI: `python $SKILL/scripts/seed_check.py && streamlit run app.py`

**2-minute demo** (reset first):

| Time | Action | Must see |
|---|---|---|
| 0:00 | Open Ops tab | 6 reports, Gulshan in red |
| 0:30 | Report a burst pipe in North Nazimabad | classification and escalation warning |
| 1:00 | Return to Ops tab | 2 hot zones, new red points |
| 1:20 | Ask "Summarize North Nazimabad and draft an advisory" | answer and two tool calls in the log |

Do not call the work done until steps 2, 6 and the demo pass. Report any step not run.
