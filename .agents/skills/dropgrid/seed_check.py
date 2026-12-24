"""Reset and verify demo data. Run from the project root.

    python .agents/skills/paani-alert-triage/scripts/seed_check.py [--api]

WARNING: this deletes all rows in the reports table.
--api also tests a running server started with FORCE_FALLBACK=1.
"""
import json
import os
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.getcwd())
import db  # noqa: E402

HOT = "ESCALATED - HOT ZONE"
API = os.getenv("API_URL", "http://127.0.0.1:8000")


def check(ok, label):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        sys.exit(1)


def call(path, form=None):
    data = urllib.parse.urlencode(form).encode() if form else None
    with urllib.request.urlopen(API + path, data=data, timeout=30) as res:
        return json.load(res), res.headers


def check_db():
    db.init_db()
    db.seed(reset=True)
    rows = db.list_reports()
    hot = [r for r in rows if r["status"] == HOT]
    check(len(rows) == 6, "6 seeded reports")
    check(len(hot) == 2 and {r["area"] for r in hot} == {"Gulshan-e-Iqbal"},
          "only Gulshan-e-Iqbal is a hot zone")


def check_api():
    health, _ = call("/health")
    check(health.get("status") == "ok", "health")
    check(health.get("llm") is False, "server is in fallback mode")

    body, headers = call("/analyze", {
        "area": "North Nazimabad",
        "description": "Pipe burst near a school",
    })
    keys = {"issue_type", "severity", "summary", "recommended_action"}
    check(set(body) == keys, "analyze returns exactly four keys")
    check((body["issue_type"], body["severity"]) == ("leakage", "high"),
          "keyword classification")
    check(headers.get("X-Analysis-Source") == "fallback", "fallback used")
    check(headers.get("X-Report-Status") == HOT, "live escalation")

    reports, _ = call("/reports")
    check(len(reports) == 7, "new report is listed")


if __name__ == "__main__":
    check_db()
    if "--api" in sys.argv:
        check_api()
        db.seed(reset=True)
        print("Demo data reset.")
