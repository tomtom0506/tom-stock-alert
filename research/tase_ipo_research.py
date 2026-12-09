"""
🔬 מחקר: הנפקות מניות בתל אביב 2015-2025 מול ת"א 125 (השערה 8).
אופליין בלבד. מופעל רק דרך .github/workflows/research.yml (הפעלה ידנית).
לא נוגע ב-stock_alerts.py, ב-index.html או בשום קובץ של האפליקציה החיה.

אושר ע"י תומר ב-9.12.2026. הכלל ורף ההצלחה נקבעו מראש
(research/2026-12-09-tase-ipos.md) ואסור לשנות אותם אחרי שרואים תוצאות.

Input: research/tase_ipos_2015_2025.csv (name, ticker, ipo_date YYYY-MM-DD), from an
official source (TASE). The script never scrapes; with no file it stops and says so.
Rule: buy at the close of the stock's 2nd trading day, hold 252 / 756 trading days (or until
its data ends = delisted -> last price, flagged). Excess = net return - TA-125 over the
same dates. Costs: 0.1% commission + 0.3% slippage per side.
Bar (both horizons): mean excess per IPO-year cohort > 0 in MORE than 55% of the
cohort-years whose horizon has completed.

Usage:  python research/tase_ipo_research.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output_tase_ipos"
IPO_FILE = HERE / "tase_ipos_2015_2025.csv"
INDEX = "^TA125.TA"
HORIZONS = {"1y": 252, "3y": 756}
FEE = 0.001
SLIP = 0.003
BAR_YEAR_SHARE = 0.55


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------- pure helpers (tested)
def yahoo_symbol(ticker):
    t = str(ticker).strip().upper()
    return t if t.endswith(".TA") else f"{t}.TA"


def round_trip_cost():
    return 2 * (FEE + SLIP)


def ipo_returns(px, idx_px, ipo_date, horizon):
    """px: the stock's price Series. Returns dict or None (no price data at all)."""
    s = px[px.index >= pd.Timestamp(ipo_date)].dropna()
    if len(s) < 2:
        return None
    entry_d = s.index[1]                                  # close of the 2nd trading day
    after = s[s.index >= entry_d]
    complete = len(after) > horizon
    exit_d = after.index[horizon] if complete else after.index[-1]
    r = float(after.loc[exit_d] / after.loc[entry_d] - 1)
    ix = idx_px.dropna()
    i0, i1 = ix[ix.index <= entry_d], ix[ix.index <= exit_d]
    if len(i0) == 0 or len(i1) == 0:
        return None
    ir = float(i1.iloc[-1] / i0.iloc[-1] - 1)
    return {"entry": str(entry_d.date()), "exit": str(exit_d.date()), "complete": bool(complete),
            "ret": r, "net": r - round_trip_cost(), "index": ir, "excess": r - round_trip_cost() - ir}


def horizon_done(ipo_date, horizon_days, data_end):
    """True when the calendar time for the horizon has passed (so a short series means
    delisting, not 'too recent')."""
    return pd.Timestamp(ipo_date) + pd.Timedelta(days=int(horizon_days * 365 / 252) + 10) <= data_end


def cohort_table(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby("year")["excess"]
    return pd.DataFrame({"n": g.size(), "mean_excess": g.mean(), "median_excess": g.median(),
                         "share_beating": df.assign(w=df.excess > 0).groupby("year")["w"].mean()})


def verdict(cohorts):
    if cohorts is None or cohorts.empty:
        return False, None
    share = float((cohorts["mean_excess"] > 0).mean())
    return share > BAR_YEAR_SHARE, share


# ---------------------------------------------------------------- data (network)
def load_ipos():
    if not IPO_FILE.exists():
        raise FileNotFoundError(f"{IPO_FILE.name} missing - needs a list of TASE IPOs 2015-2025 "
                                "(name,ticker,ipo_date) from an official source")
    df = pd.read_csv(IPO_FILE, comment="#")
    df["ipo_date"] = pd.to_datetime(df["ipo_date"])
    df = df[(df.ipo_date >= "2015-01-01") & (df.ipo_date <= "2025-12-31")]
    df["symbol"] = df["ticker"].map(yahoo_symbol)
    return df.drop_duplicates("symbol")


def download(symbols):
    import yfinance as yf
    out = {}
    symbols = sorted(set(symbols))
    for i in range(0, len(symbols), 50):
        part = symbols[i:i + 50]
        log(f"prices {i + 1}-{i + len(part)} / {len(symbols)}")
        data = yf.download(" ".join(part), start="2014-06-01", auto_adjust=False, group_by="ticker",
                           threads=True, progress=False)
        for t in part:
            try:
                df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                s = df["Adj Close"].dropna()
                if len(s):
                    if getattr(s.index, "tz", None) is not None:
                        s.index = s.index.tz_localize(None)
                    out[t] = s
            except Exception:
                continue
        time.sleep(2)
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        ipos = load_ipos()
    except FileNotFoundError as e:
        (OUTPUT_DIR / "SUMMARY.md").write_text(f"# הנפקות ת\"א — לא רץ\n\n{e}\n")
        log(str(e))
        sys.exit(1)
    prices = download(list(ipos.symbol) + [INDEX])
    idx = prices.pop(INDEX, None)
    if idx is None:
        raise RuntimeError(f"no data for {INDEX}")
    data_end = idx.index[-1]
    res, missing = {}, []
    for h, n in HORIZONS.items():
        rows = []
        for _, ipo in ipos.iterrows():
            if not horizon_done(ipo.ipo_date, n, data_end):
                continue
            px = prices.get(ipo.symbol)
            r = ipo_returns(px, idx, ipo.ipo_date, n) if px is not None else None
            if r is None:
                if h == "1y":
                    missing.append(ipo.symbol)
                continue
            rows.append({"name": ipo.get("name", ""), "symbol": ipo.symbol, "year": ipo.ipo_date.year, **r})
        coh = cohort_table(rows)
        ok, share = verdict(coh)
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"ipos_{h}.csv", index=False)
        res[h] = {"pass": bool(ok), "share_years_positive": share, "n_ipos": len(rows),
                  "share_ipos_beating": float(np.mean([r["excess"] > 0 for r in rows])) if rows else None,
                  "mean_excess": float(np.mean([r["excess"] for r in rows])) if rows else None,
                  "median_excess": float(np.median([r["excess"] for r in rows])) if rows else None,
                  "delisted_before_horizon": int(sum(not r["complete"] for r in rows)),
                  "cohorts": coh.reset_index().to_dict("records") if not coh.empty else []}
    passed = all(v["pass"] for v in res.values())
    summary = {"ipos_in_list": int(len(ipos)), "no_price_data": missing, "data_end": str(data_end.date()),
               "round_trip_cost": round_trip_cost(), "results": res, "pass": passed}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False))
    (OUTPUT_DIR / "SUMMARY.md").write_text(render_md(summary))
    log(f"done: H8 {'PASS' if passed else 'FAIL'}")


def pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def render_md(s):
    L = ["> ⚠️ הנפקות שנמחקו מהמסחר עלולות לחסור ב-yfinance, ודווקא הן הכישלונות. התוצאה כנראה טובה מדי.", "",
         f"# הנפקות ת\"א 2015–2025 מול ת\"א 125 — {'✅ עומדת ברף' if s['pass'] else '❌ לא עומדת ברף'}", "",
         f"הנפקות ברשימה: {s['ipos_in_list']}. בלי נתוני מחיר כלל: {len(s['no_price_data'])}. "
         f"נתונים עד {s['data_end']}. עלות הלוך-חזור: {pct(s['round_trip_cost'], 1)}.", ""]
    for h, r in s["results"].items():
        L += [f"## {h} — {'✅' if r['pass'] else '❌'} (שנים עם עודף חיובי: {pct(r['share_years_positive'], 0)}, רף: מעל 55%)", "",
              f"הנפקות: {r['n_ipos']}. מנצחות את המדד: {pct(r['share_ipos_beating'], 0)}. "
              f"עודף ממוצע: {pct(r['mean_excess'])}, חציוני: {pct(r['median_excess'])}. "
              f"נמחקו לפני סוף התקופה: {r['delisted_before_horizon']}.", "",
              "| שנה | הנפקות | עודף ממוצע | עודף חציוני | % מנצחות |", "|---|---|---|---|---|"]
        for c in r["cohorts"]:
            L.append(f"| {c['year']} | {c['n']} | {pct(c['mean_excess'])} | {pct(c['median_excess'])} | {pct(c['share_beating'], 0)} |")
        L.append("")
    if s["no_price_data"]:
        L.append("בלי נתוני מחיר: " + ", ".join(s["no_price_data"]))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
