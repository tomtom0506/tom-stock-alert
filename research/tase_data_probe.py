"""
🔬 בדיקת זמינות נתונים לשוק ת"א (שלב 1 של השערה 7).
אופליין בלבד. מופעל רק דרך .github/workflows/research.yml (הפעלה ידנית).
לא מושך מחקר ולא נוגע באפליקציה - רק בודק אילו מקורות רשמיים זמינים.

1. Bank of Israel official SDMX API: lists the statistical dataflows and keeps those whose
   name mentions non-residents / foreign investors / institutional investors / equities.
2. Yahoo (as used by every study here): does ^TA125.TA have history, and from when.
No secrets are used. No web pages are scraped.

Usage:  python research/tase_data_probe.py
"""

import json
import re
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output_tase_probe"
BOI_DATAFLOWS = "https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/structure/dataflow/BOI.STATISTICS?format=sdmx-json"
KEYWORDS = re.compile(r"non.?resident|foreign|institutional|equit|share|stock|תושבי חוץ|זרים|מוסדי|מניות",
                      re.IGNORECASE)


def matching_flows(payload):
    """Dataflows (id, name) whose name or description matches KEYWORDS."""
    flows = ((payload or {}).get("data") or {}).get("dataflows") or []
    out = []
    for f in flows:
        names = f.get("names") or {}
        text = " ".join([str(f.get("name", ""))] + [str(v) for v in names.values()] +
                        [str(f.get("description", ""))])
        if KEYWORDS.search(text):
            out.append({"id": f.get("id"), "name": f.get("name") or next(iter(names.values()), "")})
    return out, len(flows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = {}
    try:
        r = requests.get(BOI_DATAFLOWS, timeout=60, headers={"Accept": "application/json"})
        rep["boi_status"] = r.status_code
        flows, total = matching_flows(r.json()) if r.ok else ([], 0)
        rep["boi_total_dataflows"], rep["boi_matching"] = total, flows
        if not r.ok:
            rep["boi_body"] = r.text[:300]
    except Exception as e:
        rep["boi_error"] = f"{type(e).__name__}: {e}"
    try:
        import yfinance as yf
        s = yf.download("^TA125.TA", start="1990-01-01", progress=False)["Close"].dropna()
        rep["ta125_first"], rep["ta125_last"], rep["ta125_days"] = str(s.index[0].date()), str(s.index[-1].date()), len(s)
    except Exception as e:
        rep["ta125_error"] = f"{type(e).__name__}: {e}"
    (OUTPUT_DIR / "probe.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    L = ["# בדיקת זמינות נתונים — ת\"א", "",
         f"- בנק ישראל (SDMX): סטטוס {rep.get('boi_status', '—')}, סה\"כ dataflows: {rep.get('boi_total_dataflows', '—')}"
         + (f", שגיאה: {rep['boi_error']}" if "boi_error" in rep else ""),
         f"- ת\"א 125 ב-yfinance: {rep.get('ta125_first', '—')} עד {rep.get('ta125_last', '—')} "
         f"({rep.get('ta125_days', '—')} ימים)" + (f", שגיאה: {rep['ta125_error']}" if "ta125_error" in rep else ""),
         "", "## dataflows רלוונטיים בבנק ישראל", ""]
    for f in rep.get("boi_matching", []):
        L.append(f"- `{f['id']}` — {f['name']}")
    (OUTPUT_DIR / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
