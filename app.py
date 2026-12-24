"""Streamlit Command Center UI for Paani Alert Triage (HTTP-only client)."""
from __future__ import annotations

import html
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))


def _sync_streamlit_secrets() -> None:
    """Copy top-level Streamlit Secrets into os.environ for cloud deployment."""
    secret_keys = ("API_URL", "GEMINI_API_KEY", "GEMINI_MODEL", "FORCE_FALLBACK")
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in secret_keys:
        try:
            if key in secrets:
                val = str(secrets[key]).strip()
                if val:
                    os.environ.setdefault(key, val)
        except Exception:
            continue


_sync_streamlit_secrets()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def _parse_local_api(url: str) -> tuple[bool, str, int]:
    """Return (is_local, host, port) for http://localhost|127.0.0.1 URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host in ("127.0.0.1", "localhost"):
        port = parsed.port or 8000
        return True, host, port
    return False, host, parsed.port or 80


@st.cache_resource(show_spinner=False)
def _ensure_embedded_backend(api_url: str) -> str | None:
    """Start the FastAPI backend in a background thread when deploying standalone (e.g. Streamlit Cloud).

    Returns None on success (or when an external/already-running API is used),
    or an error string if the embedded backend fails to start.
    """
    is_local, host, port = _parse_local_api(api_url)
    if not is_local:
        return None

    # Use an already-running local uvicorn server if present (e.g. 2-terminal dev).
    try:
        r = requests.get(f"{api_url}/health", timeout=1.5)
        if r.status_code == 200:
            return None
    except Exception:
        pass

    try:
        import uvicorn
        import main as backend_main

        class _NoSignalServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                # Signal handlers cannot be installed outside Python's main thread.
                return

        config = uvicorn.Config(
            backend_main.app,
            host=host,
            port=port,
            log_level="warning",
            loop="asyncio",
            lifespan="on",
        )
        server = _NoSignalServer(config)
        thread = threading.Thread(
            target=server.run,
            name="paani-embedded-api",
            daemon=True,
        )
        thread.start()

        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                r = requests.get(f"{api_url}/health", timeout=1.0)
                if r.status_code == 200:
                    return None
            except Exception:
                pass
            time.sleep(0.2)

        return f"Embedded backend started on {api_url} but did not respond within 10s."
    except Exception as exc:
        return f"Failed to start embedded backend: {exc}"

SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
SEVERITY_COLOR = {
    "critical": "#EF4444",
    "high": "#F97316",
    "medium": "#F59E0B",
    "low": "#38BDF8",
}
SEVERITY_EMOJI = {
    "critical": "🔴",
    "high": "🟠",
    "medium": "🟡",
    "low": "🔵",
}
ISSUE_ICON = {
    "flooding": "🌊",
    "leakage": "💧",
    "shortage": "🚱",
    "other": "⚠️",
}
STATUS_ESCALATED = "ESCALATED - HOT ZONE"
STATUS_RESOLVED = "RESOLVED"

FALLBACK_START_HINT = (
    "Start the API first from the project root:\n"
    "- **Windows PowerShell:** `$env:FORCE_FALLBACK=1; uvicorn main:app --port 8000`\n"
    "- **macOS / Linux / Git Bash:** `FORCE_FALLBACK=1 uvicorn main:app --port 8000`"
)

st.set_page_config(
    page_title="Paani Alert · Karachi Water Triage",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom visual styling — Coastal Command Center aesthetic
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Hero Banner */
.paani-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, #062038 0%, #0B3A5D 50%, #0E6BA8 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 18px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 14px 34px rgba(2, 22, 40, 0.28);
    color: #F8FAFC;
}
.paani-hero::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -8%;
    width: 340px;
    height: 340px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(34, 211, 238, 0.26) 0%, rgba(14, 165, 233, 0) 70%);
    pointer-events: none;
}
.hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.15;
    color: #FFFFFF;
}
.hero-sub {
    margin: 0.35rem 0 0 0;
    font-size: 0.96rem;
    color: rgba(226, 232, 240, 0.9);
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    border: 1px solid rgba(255, 255, 255, 0.25);
    backdrop-filter: blur(8px);
}
.pill-live { background: rgba(16, 185, 129, 0.22); color: #A7F3D0; border-color: rgba(52, 211, 153, 0.5); }
.pill-ai   { background: rgba(56, 189, 248, 0.24); color: #BAE6FD; border-color: rgba(56, 189, 248, 0.55); }
.pill-fb   { background: rgba(245, 158, 11, 0.24); color: #FDE68A; border-color: rgba(251, 191, 36, 0.55); }
.pill-off  { background: rgba(239, 68, 68, 0.28); color: #FECACA; border-color: rgba(248, 113, 113, 0.55); }

@keyframes pulse-dot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.35); opacity: 0.65; }
}
.dot {
    width: 8px; height: 8px; border-radius: 50%; display: inline-block;
    animation: pulse-dot 1.8s ease-in-out infinite;
}

/* Hot-zone ticker strip */
.hot-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(249, 115, 22, 0.12));
    border: 1px solid rgba(239, 68, 68, 0.45);
    border-left: 5px solid #EF4444;
    border-radius: 12px;
    padding: 0.68rem 1.05rem;
    margin-bottom: 1rem;
    font-size: 0.9rem;
}

/* Triage Result Card */
.triage-card {
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    border: 1px solid rgba(14, 165, 233, 0.35);
    background: linear-gradient(155deg, rgba(14, 165, 233, 0.08), rgba(15, 23, 42, 0.03));
    margin-top: 0.8rem;
}
.triage-card-hot {
    border-color: rgba(239, 68, 68, 0.55);
    background: linear-gradient(155deg, rgba(239, 68, 68, 0.12), rgba(249, 115, 22, 0.05));
}
.triage-chip {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    margin-right: 0.45rem;
    margin-bottom: 0.35rem;
    letter-spacing: 0.03em;
}
.action-box {
    margin-top: 0.7rem;
    padding: 0.75rem 0.95rem;
    border-radius: 10px;
    border-left: 4px solid #0EA5E9;
    background: rgba(14, 165, 233, 0.10);
    font-size: 0.92rem;
}

/* Metric card polish */
div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    background: linear-gradient(180deg, rgba(14, 165, 233, 0.06), rgba(14, 165, 233, 0.01));
}

/* Tab labels */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* Sidebar brand card */
.side-card {
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 12px;
    padding: 0.8rem 0.9rem;
    background: rgba(14, 165, 233, 0.07);
    margin-bottom: 0.8rem;
    font-size: 0.84rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# HTTP helpers (strictly HTTP only — never imports db.py)
# ---------------------------------------------------------------------------

def api_health() -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_areas() -> list[str]:
    r = requests.get(f"{API_URL}/areas", timeout=6)
    r.raise_for_status()
    return list(r.json().get("areas", {}).keys())


def api_reports() -> list[dict[str, Any]]:
    r = requests.get(f"{API_URL}/reports", timeout=8)
    r.raise_for_status()
    return r.json()


def api_analyze(
    area: str,
    description: str,
    uploaded_file: Any | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    data = {"area": area, "description": description}
    files = None
    if uploaded_file is not None:
        files = {
            "image": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "image/jpeg",
            )
        }
    r = requests.post(f"{API_URL}/analyze", data=data, files=files, timeout=35)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(f"API error ({r.status_code}): {detail}")
    return r.json(), dict(r.headers)


def api_copilot(message: str) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/copilot", json={"message": message}, timeout=40)
    r.raise_for_status()
    return r.json()


def api_resolve(report_id: int) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/reports/{report_id}/resolve", timeout=8)
    r.raise_for_status()
    return r.json()


def api_reset() -> dict[str, Any]:
    r = requests.post(f"{API_URL}/reports/reset", timeout=8)
    r.raise_for_status()
    return r.json()


def _format_time(iso_ts: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return dt.strftime("%b %d, %H:%M UTC")
    except Exception:
        return iso_ts


def _spread_overlapping_points(df: pd.DataFrame) -> pd.DataFrame:
    """Apply a tiny visual spiral offset to identical coords so stacked alerts stay visible."""
    if df.empty:
        return df
    out = df.copy()
    counts: dict[tuple[float, float], int] = {}
    new_lats: list[float] = []
    new_lngs: list[float] = []
    for _, row in out.iterrows():
        key = (round(float(row["lat"]), 4), round(float(row["lng"]), 4))
        idx = counts.get(key, 0)
        counts[key] = idx + 1
        if idx == 0:
            new_lats.append(float(row["lat"]))
            new_lngs.append(float(row["lng"]))
        else:
            ring = (idx + 1) // 2
            offset = 0.0022 * ring
            dlat = offset if idx % 2 == 1 else -offset
            dlng = offset if (idx % 4 in (1, 2)) else -offset
            new_lats.append(float(row["lat"]) + dlat)
            new_lngs.append(float(row["lng"]) + dlng)
    out["lat"] = new_lats
    out["lng"] = new_lngs
    return out


# ---------------------------------------------------------------------------
# Ensure backend is reachable (auto-starts in-process on Streamlit Cloud)
# ---------------------------------------------------------------------------

backend_boot_error = _ensure_embedded_backend(API_URL)
health = api_health()
api_online = health is not None and health.get("status") == "ok"
llm_live = bool(health and health.get("llm"))

# ---------------------------------------------------------------------------
# Hero Header (no leading indentation so Markdown won't render code blocks)
# ---------------------------------------------------------------------------

if api_online:
    status_pill = '<span class="pill pill-live"><span class="dot" style="background:#34D399"></span> API Online</span>'
    mode_pill = (
        '<span class="pill pill-ai">✦ Gemini Vision AI</span>'
        if llm_live
        else '<span class="pill pill-fb">⚡ Fallback Classifier</span>'
    )
else:
    status_pill = '<span class="pill pill-off"><span class="dot" style="background:#F87171"></span> API Offline</span>'
    mode_pill = ""

st.markdown(
    f"""<div class="paani-hero">
<div class="hero-top">
<div>
<h1 class="hero-title">💧 Paani Alert · DropGrid</h1>
<p class="hero-sub">Karachi Water Incident Triage &amp; Hot-Zone Command — Citizen Signal → AI Classification → Dispatch Action</p>
</div>
<div class="badge-row">{status_pill}{mode_pill}</div>
</div>
</div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Control Deck
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🎛️ Command Deck")
    st.markdown(
        f"""<div class="side-card">
<b>Backend Endpoint</b><br/>
<code>{API_URL}</code><br/><br/>
<b>Hot-Zone Rule</b><br/>
2+ open reports in the same Karachi zone automatically escalate every open incident to
<span style="color:#EF4444;font-weight:700;">ESCALATED - HOT ZONE</span>.
</div>""",
        unsafe_allow_html=True,
    )

    st.markdown("**Map Legend**")
    st.markdown(
        "- 🔴 **Red** — Escalated Hot Zone (2+ open)\n"
        "- 🔵 **Blue** — Open Incident\n"
        "- 🟢 **Green** — Resolved"
    )

    st.divider()
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Refresh", width="stretch"):
            st.rerun()
    with col_r2:
        if st.button("♻️ Reset Demo", width="stretch", disabled=not api_online):
            try:
                api_reset()
                st.session_state.pop("last_triage", None)
                st.toast("Reset to 6 seeded Karachi incidents!", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Reset failed: {exc}")

    st.caption("Demo data uses approximate Karachi coordinates. Public advisories are draft-only.")


if not api_online:
    extra = f"\n\n**Startup detail:** `{backend_boot_error}`" if backend_boot_error else ""
    st.error(
        f"⚠️ **Cannot reach the Paani Alert backend at `{API_URL}`.**{extra}\n\n{FALLBACK_START_HINT}"
    )
    st.stop()

try:
    areas = api_areas()
    reports = api_reports()
except Exception as exc:
    st.error(f"Failed to load data from backend `{API_URL}`: {exc}\n\n{FALLBACK_START_HINT}")
    st.stop()

# Hot-zone alert banner across the top when zones are escalated
hot_zones_list = sorted({r["area"] for r in reports if r["status"] == STATUS_ESCALATED})
if hot_zones_list:
    zones_html = " · ".join(f"<b>{z}</b>" for z in hot_zones_list)
    st.markdown(
        f"""<div class="hot-banner">
<div>🚨 <b>ACTIVE HOT-ZONE ESCALATION:</b> {zones_html}</div>
<div style="font-size:0.8rem;opacity:0.85;">{len(hot_zones_list)} distinct area(s) require priority dispatch</div>
</div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Three Core Tabs (matching SKILL.md)
# ---------------------------------------------------------------------------

tab_report, tab_ops, tab_copilot = st.tabs(
    ["📣 Report Issue", "🗺️ Ops Map & Queue", "🤖 AI Dispatch Copilot"]
)

# =========================== TAB 1: Report Issue ===========================
with tab_report:
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.subheader("Submit a Karachi Water Incident")
        st.caption(
            "Report shortages, pipe bursts, sewage overflows, or rain flooding. "
            "Add a description, a photo, or both."
        )

        # Quick-fill demo scenario chips for fast live demos
        st.markdown("**Quick demo scenarios:**")
        sc1, sc2, sc3 = st.columns(3)
        if sc1.button("💧 Burst Pipe (N. Nazimabad)", width="stretch"):
            st.session_state["report_area_select"] = "North Nazimabad"
            st.session_state["report_desc_input"] = "Pipe burst near a school"
            st.rerun()
        if sc2.button("🌊 Sewage Flood (Korangi)", width="stretch"):
            st.session_state["report_area_select"] = "Korangi"
            st.session_state["report_desc_input"] = "Sewage overflow entering homes near electric pole"
            st.rerun()
        if sc3.button("🚱 No Water (Orangi Town)", width="stretch"):
            st.session_state["report_area_select"] = "Orangi Town"
            st.session_state["report_desc_input"] = "No water supply for a week, residents need tanker"
            st.rerun()

        if "report_area_select" not in st.session_state and areas:
            st.session_state["report_area_select"] = areas[0]
        if st.session_state.pop("clear_desc_next", False):
            st.session_state["report_desc_input"] = ""
        if "report_desc_input" not in st.session_state:
            st.session_state["report_desc_input"] = ""

        with st.form("report_issue_form", clear_on_submit=False):
            selected_area = st.selectbox(
                "Karachi Area",
                options=areas,
                key="report_area_select",
            )
            description = st.text_area(
                "Describe the incident",
                placeholder="e.g., Main water pipe burst outside the school, street flooding fast...",
                height=115,
                key="report_desc_input",
            )
            uploaded_image = st.file_uploader(
                "Attach a photo (optional · JPEG, PNG, or WebP · max 5 MB)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            submitted = st.form_submit_button(
                "🚀 Analyze & Submit Report",
                type="primary",
                width="stretch",
            )

        if submitted:
            if not description.strip() and uploaded_image is None:
                st.warning("Please enter a description or upload a photo before submitting.")
            else:
                with st.spinner("Triaging incident and updating hot-zone radar..."):
                    try:
                        body, headers = api_analyze(selected_area, description, uploaded_image)
                        norm_headers = {k.lower(): v for k, v in headers.items()}
                        st.session_state["last_triage"] = {
                            "area": selected_area,
                            "body": body,
                            "report_id": norm_headers.get("x-report-id", "—"),
                            "status": norm_headers.get("x-report-status", "OPEN"),
                            "source": norm_headers.get("x-analysis-source", "fallback"),
                            "has_image": uploaded_image is not None,
                        }
                        st.session_state["clear_desc_next"] = True
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    with right:
        st.subheader("Live Triage Result")
        last = st.session_state.get("last_triage")
        if not last:
            st.info(
                "Submit an incident on the left (or click a quick demo scenario) to see "
                "real-time AI triage, severity scoring, recommended action, and automatic hot-zone escalation."
            )
            # Show concise zone heat preview
            open_by_area = {}
            for r in reports:
                if r["status"] != STATUS_RESOLVED:
                    open_by_area[r["area"]] = open_by_area.get(r["area"], 0) + 1
            if open_by_area:
                st.markdown("**Zones 1 report away from Hot-Zone escalation:**")
                watch = [a for a, cnt in open_by_area.items() if cnt == 1]
                if watch:
                    st.caption(" · ".join(sorted(watch)))
                else:
                    st.caption("None right now.")
        else:
            b = last["body"]
            status = last["status"]
            source = last["source"]
            sev = b["severity"]
            itype = b["issue_type"]
            is_hot = status == STATUS_ESCALATED
            sev_color = SEVERITY_COLOR.get(sev, "#0EA5E9")
            source_label = "Gemini AI" if source == "gemini" else "Keyword Fallback"
            source_bg = "#0284C7" if source == "gemini" else "#B45309"

            if is_hot:
                st.warning(
                    f"🚨 **HOT-ZONE ESCALATED:** **{last['area']}** now has 2+ open reports! "
                    f"All open incidents in this zone have been escalated to **{STATUS_ESCALATED}**."
                )

            card_cls = "triage-card triage-card-hot" if is_hot else "triage-card"
            safe_area = html.escape(str(last["area"]))
            safe_summary = html.escape(str(b["summary"]))
            safe_action = html.escape(str(b["recommended_action"]))
            safe_id = html.escape(str(last["report_id"]))
            st.markdown(
                f"""<div class="{card_cls}">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
<span style="font-weight:800;font-size:1.05rem;">Report #{safe_id} · {safe_area}</span>
<span class="triage-chip" style="background:{source_bg};color:#FFF;margin:0;">{source_label}</span>
</div>
<div>
<span class="triage-chip" style="background:#0F172A;color:#E2E8F0;">{ISSUE_ICON.get(itype, '⚠️')} {itype}</span>
<span class="triage-chip" style="background:{sev_color};color:#FFF;">{sev}</span>
<span class="triage-chip" style="background:{'#DC2626' if is_hot else '#0EA5E9'};color:#FFF;">{status}</span>
</div>
<p style="margin:0.75rem 0 0.2rem 0;font-weight:600;font-size:0.9rem;opacity:0.78;">Summary</p>
<p style="margin:0;font-size:1rem;">{safe_summary}</p>
<div class="action-box">
<b>Recommended Dispatch Action</b><br/>
{safe_action}
</div>
</div>""",
                unsafe_allow_html=True,
            )

            with st.expander("Inspect raw response JSON & headers"):
                st.json(
                    {
                        "body": b,
                        "headers": {
                            "X-Report-Id": last["report_id"],
                            "X-Report-Status": status,
                            "X-Analysis-Source": source,
                        },
                    }
                )


# =========================== TAB 2: Ops Map & Queue ========================
with tab_ops:
    df = pd.DataFrame(reports)
    if df.empty:
        st.info("No reports yet. Click **Reset Demo** in the sidebar to load sample incidents.")
    else:
        open_df = df[df["status"] != STATUS_RESOLVED]
        hot_zones_count = int(open_df[open_df["status"] == STATUS_ESCALATED]["area"].nunique())
        critical_count = int((open_df["severity"] == "critical").sum())
        resolved_count = int((df["status"] == STATUS_RESOLVED).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Open Incidents", len(open_df))
        m2.metric("Escalated Hot Zones", hot_zones_count, help="Distinct Karachi areas with 2+ open reports")
        m3.metric("Critical Open", critical_count)
        m4.metric("Resolved", resolved_count)

        st.markdown("")
        map_col, chart_col = st.columns([1.65, 1], gap="large")

        with map_col:
            st.subheader("Karachi Incident Radar")
            map_df = _spread_overlapping_points(df)
            map_df["color"] = map_df["status"].apply(
                lambda s: "#EF4444"
                if s == STATUS_ESCALATED
                else ("#10B981" if s == STATUS_RESOLVED else "#0EA5E9")
            )
            map_df["size"] = map_df["severity"].map(
                {"critical": 260, "high": 200, "medium": 150, "low": 120}
            ).fillna(140)
            st.map(
                map_df,
                latitude="lat",
                longitude="lng",
                color="color",
                size="size",
                zoom=11,
            )

        with chart_col:
            st.subheader("Open Load by Zone")
            if not open_df.empty:
                zone_counts = (
                    open_df.groupby(["area", "status"])
                    .size()
                    .unstack(fill_value=0)
                )
                bar_colors = [
                    "#EF4444" if col == STATUS_ESCALATED else "#0EA5E9"
                    for col in zone_counts.columns
                ]
                st.bar_chart(
                    zone_counts,
                    color=bar_colors,
                    height=240,
                )
                st.caption("Red = Escalated Hot Zone · Blue = Open")

                sev_counts = (
                    open_df["severity"]
                    .value_counts()
                    .reindex(["critical", "high", "medium", "low"], fill_value=0)
                )
                st.markdown("**Open by Severity**")
                sc_df = pd.DataFrame({"severity": sev_counts.index, "count": sev_counts.values}).set_index("severity")
                st.bar_chart(sc_df, height=160)
            else:
                st.success("All incidents are resolved!")

        st.divider()
        st.subheader("Prioritized Dispatch Queue")

        f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
        status_filter = f1.selectbox(
            "Filter Status",
            options=["All", STATUS_ESCALATED, "OPEN", STATUS_RESOLVED],
        )
        severity_filter = f2.selectbox(
            "Filter Severity",
            options=["All", "critical", "high", "medium", "low"],
        )
        area_filter = f3.selectbox(
            "Filter Area",
            options=["All"] + sorted(df["area"].unique().tolist()),
        )

        qdf = df.copy()
        if status_filter != "All":
            qdf = qdf[qdf["status"] == status_filter]
        if severity_filter != "All":
            qdf = qdf[qdf["severity"] == severity_filter]
        if area_filter != "All":
            qdf = qdf[qdf["area"] == area_filter]

        qdf["_esc_rank"] = qdf["status"].map(
            {STATUS_ESCALATED: 0, "OPEN": 1, STATUS_RESOLVED: 2}
        ).fillna(1)
        qdf["_sev_rank"] = qdf["severity"].map(SEVERITY_RANK).fillna(9)
        qdf = qdf.sort_values(by=["_esc_rank", "_sev_rank", "id"], ascending=[True, True, False])

        display_df = qdf[["id", "area", "status", "severity", "issue_type", "summary", "created_at"]].copy()
        display_df["severity"] = display_df["severity"].apply(
            lambda s: f"{SEVERITY_EMOJI.get(s, '')} {s.upper()}"
        )
        display_df["issue_type"] = display_df["issue_type"].apply(
            lambda t: f"{ISSUE_ICON.get(t, '')} {t}"
        )
        display_df["created_at"] = display_df["created_at"].apply(_format_time)
        display_df.columns = ["ID", "Area", "Status", "Severity", "Type", "Summary", "Reported"]

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
        )

        # Dispatcher action: resolve an open incident
        if not open_df.empty:
            with st.expander("✅ Dispatcher Action — Mark Incident Resolved"):
                open_options = {
                    f"#{row['id']} · {row['area']} ({row['severity']}) — {row['summary'][:55]}": int(row["id"])
                    for _, row in open_df.iterrows()
                }
                chosen_label = st.selectbox("Select open incident", list(open_options.keys()))
                if st.button("Mark as Resolved", type="primary"):
                    try:
                        api_resolve(open_options[chosen_label])
                        st.toast(f"Resolved incident #{open_options[chosen_label]}", icon="✅")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not resolve report: {exc}")


# =========================== TAB 3: AI Dispatch Copilot ====================
with tab_copilot:
    st.subheader("AI Dispatch Copilot")
    st.caption(
        "Ask for a live Karachi zone summary or draft a resident advisory. "
        "Every tool call is logged transparently. Advisories are draft-only and never auto-sent."
    )

    if "copilot_messages" not in st.session_state:
        st.session_state["copilot_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Assalam-o-Alaikum, Dispatcher! I can inspect live zone data from `paani.db` "
                    "and draft public advisories. Try asking: *\"Summarize North Nazimabad and draft an advisory\"*."
                ),
                "tool_calls": [],
            }
        ]

    # One-click quick prompts
    qp1, qp2, qp3 = st.columns(3)
    queued_prompt: str | None = None
    if qp1.button("📋 Summarize North Nazimabad + Advisory", width="stretch"):
        queued_prompt = "Summarize North Nazimabad and draft an advisory"
    if qp2.button("🚨 Status of Gulshan-e-Iqbal", width="stretch"):
        queued_prompt = "What is the current status of Gulshan-e-Iqbal?"
    if qp3.button("🌊 Korangi Summary + Advisory", width="stretch"):
        queued_prompt = "Summarize Korangi and draft an advisory"

    # Render chat history
    for msg in st.session_state["copilot_messages"]:
        avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                with st.expander(f"Tool-call log ({len(tool_calls)} call(s))"):
                    for i, tc in enumerate(tool_calls, start=1):
                        st.markdown(f"**{i}. `{tc['name']}`**")
                        c_args, c_res = st.columns(2)
                        with c_args:
                            st.caption("Arguments")
                            st.json(tc["args"])
                        with c_res:
                            st.caption("Result")
                            st.json(tc["result"])

    user_prompt = st.chat_input("Ask about any Karachi zone or request an advisory draft...")
    prompt_to_send = queued_prompt or user_prompt

    if prompt_to_send:
        st.session_state["copilot_messages"].append(
            {"role": "user", "content": prompt_to_send, "tool_calls": []}
        )
        with st.spinner("Consulting live incident database..."):
            try:
                reply = api_copilot(prompt_to_send)
                st.session_state["copilot_messages"].append(
                    {
                        "role": "assistant",
                        "content": reply.get("answer", ""),
                        "tool_calls": reply.get("tool_calls", []),
                    }
                )
            except Exception as exc:
                st.session_state["copilot_messages"].append(
                    {
                        "role": "assistant",
                        "content": f"⚠️ Copilot request failed: {exc}",
                        "tool_calls": [],
                    }
                )
        st.rerun()

    # Dedicated top-level summary expander matching SKILL.md expectations
    all_calls = [
        tc
        for m in st.session_state["copilot_messages"]
        for tc in (m.get("tool_calls") or [])
    ]
    if all_calls:
        with st.expander("Tool-call log"):
            st.json(all_calls)