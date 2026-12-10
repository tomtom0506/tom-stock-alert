"""
🔬 מחקר: ענקיות "זולות מהרגיל שלהן" לפי מכפיל רווח (השערה 9).
אופליין בלבד. מופעל רק דרך .github/workflows/research.yml (הפעלה ידנית).
לא נוגע ב-stock_alerts.py, ב-index.html או בשום קובץ של האפליקציה החיה.

אושר ע"י תומר ב-10.12.2026. הכלל, הבקרות ורף ההצלחה נקבעו מראש
(research/2026-12-10-megacap-cheap-pe.md) ואסור לשנות אותם אחרי שרואים תוצאות.

Rule (checked on each month's last trading day, executed at the next close):
  megacaps   the 20 S&P 500 members with the highest 252-day average dollar volume
             (point-in-time, same as megacap_dip_research)
  P/E        split-adjusted close x split-adjusted shares / TTM net income, from the last
             SEC filing known that day (winners_research.fundamentals_at); only NI > 0
  cheap      P/E at least 20% below the stock's own median monthly P/E of the previous
             60 months (needs >= 36 months of history)
  portfolio  equal weight in every cheap megacap, re-balanced monthly; none cheap -> 100% SPY
Controls: placebo = the same NUMBER of megacaps each month, picked at random (20 seeds,
  median CAGR); equal-weight all 20 megacaps (reported only).
Bar (test 2010-01-01..2021-11-19 AND holdout 2021-11-20..today): CAGR >= SPY + 2%,
  CAGR > placebo median, max drawdown no worse than SPY's by more than 5 points.

Usage:  python research/megacap_cheap_pe_research.py            # test period
        python research/megacap_cheap_pe_research.py --holdout  # holdout - ONE run, after the test results are written
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import breadth_lowvol_research as B  # noqa: E402
import megacap_dip_research as M  # noqa: E402

OUTPUT_DIR = HERE / "output_megacap_cheap_pe"
TEST_START = pd.Timestamp("2010-01-01")
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CHEAP_DISCOUNT = 0.20
HIST_MONTHS = 60
HIST_MIN = 36
PLACEBO_SEEDS = 20
BAR_EXCESS = 0.02
BAR_EXTRA_DD = 0.05


# ---------------------------------------------------------------- pure helpers (tested)
def is_cheap(pe_now, pe_hist, discount=CHEAP_DISCOUNT, min_hist=HIST_MIN):
    """pe_hist: earlier monthly P/E values (positive only). Cheap = now <= (1-discount) x median."""
    h = [x for x in pe_hist if x is not None and np.isfinite(x) and x > 0]
    if pe_now is None or not np.isfinite(pe_now) or pe_now <= 0 or len(h) < min_hist:
        return False
    return pe_now <= (1 - discount) * float(np.median(h))


def cheap_by_month(pe_table, mega_sets, discount=CHEAP_DISCOUNT, months=HIST_MONTHS, min_hist=HIST_MIN):
    """pe_table: DataFrame month_end x ticker of P/E (NaN where unknown / NI<=0).
    Returns {month_end: [cheap megacaps]} using only P/E known up to that month."""
    out = {}
    idx = list(pe_table.index)
    for k, me in enumerate(idx):
        mega = mega_sets.get(me, [])
        hist = pe_table.iloc[max(0, k - months):k]
        out[me] = [t for t in mega if t in pe_table.columns
                   and is_cheap(pe_table.at[me, t], hist[t].tolist(), discount, min_hist)]
    return out


def monthly_targets(days, picks):
    """picks: {month_end: [tickers]} -> daily targets for B.simulate (monthly re-balance)."""
    keys = sorted(picks)
    out, j, cur = {}, -1, None
    for d in days:
        while j + 1 < len(keys) and keys[j + 1] <= d:
            j += 1
            names = picks[keys[j]]
            cur = ({t: 1.0 / len(names) for t in names} if names else {B.ETF: 1.0})
            cur["_m"] = keys[j].strftime("%Y-%m")
        if cur is not None:
            out[d] = cur
    return out


def placebo_picks(picks, mega_sets, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for me, names in picks.items():
        pool = mega_sets.get(me, [])
        k = min(len(names), len(pool))
        out[me] = sorted(rng.choice(pool, size=k, replace=False).tolist()) if k else []
    return out


def verdict(strat, spy, placebo_cagr):
    return (strat["cagr"] >= spy["cagr"] + BAR_EXCESS and strat["cagr"] > placebo_cagr
            and abs(strat["max_dd"]) <= abs(spy["max_dd"]) + BAR_EXTRA_DD)


# ---------------------------------------------------------------- data (network)
def load_sec(tickers):
    import requests
    import winners_research as W
    s = requests.Session()
    s.headers.update({"User-Agent": W.SEC_UA, "Accept-Encoding": "gzip, deflate"})
    mode, diag = W.probe_sec(s)
    if mode is None:
        raise RuntimeError(f"SEC refused: {diag}")
    r = s.get(SEC_TICKERS_URL, timeout=30)
    r.raise_for_status()
    cik = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in r.json().values()}
    parsed = {}
    for t in sorted(tickers):
        if t not in cik:
            continue
        f = W.fetch_facts(cik[t], s)
        if f:
            parsed[t] = W.parse_company(f)
        time.sleep(0.12)
    return parsed, W


def load_splits(tickers):
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            sp = yf.Ticker(t).splits
            out[t] = [(d.strftime("%Y-%m-%d"), float(v)) for d, v in sp[sp > 0].items()]
        except Exception:
            out[t] = []
    return out


def pe_table_for(month_ends, tickers, close, parsed, splits, W):
    rows = {}
    for me in month_ends:
        asof = me.strftime("%Y-%m-%d")
        row = {}
        for t in tickers:
            p = parsed.get(t)
            px = close.at[me, t] if t in close.columns else np.nan
            if p is None or not np.isfinite(px):
                continue
            f = W.fundamentals_at(p, asof, splits.get(t, []))
            if f and f.get("net_income") and f["net_income"] > 0 and f.get("shares_adj"):
                row[t] = px * f["shares_adj"] / f["net_income"]
        rows[me] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(month_ends)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="2021-11-20..today - ONE run, after the test results are written")
    args = ap.parse_args()
    tag = "holdout" if args.holdout else "test"
    start = pd.Timestamp(B.HOLDOUT_START) if args.holdout else TEST_START
    end = pd.Timestamp("2100-01-01") if args.holdout else pd.Timestamp(B.HOLDOUT_START) - pd.Timedelta(days=1)
    out_dir = OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [(d, s) for d, s in B.load_members() if d >= pd.Timestamp("1998-01-01")]
    ever = sorted(set().union(*[s for _, s in rows]))
    _, spy, irx = B.load_market()
    adj, close, vol = M.download(ever)
    days = spy.index.intersection(adj.index)
    adj, close, vol, spy = adj.reindex(days), close.reindex(days), vol.reindex(days), spy.reindex(days)
    end = min(end, days[-1])
    member = B.membership_matrix(rows, days, list(adj.columns))
    sets = M.megacap_sets(close, vol, member)
    sets = {k: v for k, v in sets.items() if k >= pd.Timestamp("2004-01-01")}
    names = sorted(set().union(*sets.values()))
    B.log(f"{len(names)} tickers were megacaps at some month since 2004")
    parsed, W = load_sec(names)
    B.log(f"SEC facts for {len(parsed)}/{len(names)}")
    splits = load_splits(names)
    month_ends = sorted(sets)
    pe = pe_table_for(month_ends, names, close, parsed, splits, W)
    picks = cheap_by_month(pe, sets)

    rets, n_bad = B.clean_returns(adj)
    rets[B.ETF] = spy.pct_change(fill_method=None)
    cash_ret = (irx.reindex(days).ffill() / 100 / 252).shift(1).fillna(0.0)
    rets[B.CASH] = cash_ret

    def run(p):
        eq, tr, _ = B.simulate(B.orders_from_targets(monthly_targets(days, p), start, end), rets, start, end)
        return eq, tr

    eq, trades = run(picks)
    win_picks = {k: v for k, v in picks.items() if start <= k <= end}
    res = {"strategy": {**B.metrics(eq, cash_ret), "trades": len(trades),
                        "months_with_picks": int(sum(bool(v) for v in win_picks.values())),
                        "avg_names": float(np.mean([len(v) for v in win_picks.values()])) if win_picks else 0.0}}
    spy_eq, _, _ = B.simulate(B.orders_from_targets({d: {B.ETF: 1.0} for d in days}, start, end), rets, start, end)
    res["spy"] = B.metrics(spy_eq, cash_ret)
    ew, _ = run({k: list(v) for k, v in sets.items()})
    res["megacaps_equal_weight"] = B.metrics(ew, cash_ret)
    plc = [B.metrics(run(placebo_picks(picks, sets, s))[0], cash_ret) for s in range(PLACEBO_SEEDS)]
    plc_cagr = float(np.median([p["cagr"] for p in plc]))
    res["placebo"] = {"median_cagr": plc_cagr, "median_max_dd": float(np.median([p["max_dd"] for p in plc])),
                      "beat_by_strategy": int(sum(res["strategy"]["cagr"] > p["cagr"] for p in plc))}
    passed = bool(verdict(res["strategy"], res["spy"], plc_cagr))
    pd.DataFrame({"strategy": eq, "spy": spy_eq, "megacaps_ew": ew}).to_csv(out_dir / "equity_curves.csv")
    (out_dir / "cheap_by_month.json").write_text(json.dumps({str(k.date()): v for k, v in win_picks.items()}, indent=1))
    pe.to_csv(out_dir / "pe_table.csv")
    summary = {"run": tag, "period": [str(start.date()), str(end.date())], "results": res, "pass": passed,
               "sec_coverage": [len(parsed), len(names)], "bad_returns_masked": n_bad}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "SUMMARY.md").write_text(render_md(summary, win_picks))
    B.log(f"done: H9 {'PASS' if passed else 'FAIL'}")


def render_md(s, picks):
    R = s["results"]
    st, sp, pl, ew = R["strategy"], R["spy"], R["placebo"], R["megacaps_equal_weight"]
    recent = [f"- {k.date()}: {', '.join(v) or '— (SPY)'}" for k, v in sorted(picks.items())[-6:]]
    L = ["> ⚠️ ענקיות שקרסו ונמחקו חסרות ב-yfinance. התוצאה כנראה טובה מדי.", "",
         f"# ענקיות זולות מהרגיל — {'תקופת בקרה' if s['run'] == 'holdout' else 'תקופת בדיקה'} "
         f"{s['period'][0]} עד {s['period'][1]} — {'✅ עומדת ברף' if s['pass'] else '❌ לא עומדת ברף'}", "",
         "| | תשואה שנתית | ירידה מקסימלית | Sharpe |", "|---|---|---|---|",
         f"| **השערה 9 (זולות ב-20%+)** | {B.pct(st['cagr'])} | {B.pct(st['max_dd'])} | {B.num(st['sharpe'])} |",
         f"| פלצבו (חציון של {PLACEBO_SEEDS}) | {B.pct(pl['median_cagr'])} | {B.pct(pl['median_max_dd'])} | |",
         f"| כל 20 הענקיות, משקל שווה (לעיון) | {B.pct(ew['cagr'])} | {B.pct(ew['max_dd'])} | {B.num(ew['sharpe'])} |",
         f"| SPY | {B.pct(sp['cagr'])} | {B.pct(sp['max_dd'])} | {B.num(sp['sharpe'])} |", "",
         f"השערה 9 ניצחה {pl['beat_by_strategy']}/{PLACEBO_SEEDS} ריצות פלצבו. חודשים עם מניות זולות: "
         f"{st['months_with_picks']}, ממוצע מניות בתיק: {st['avg_names']:.1f}, עסקאות: {st['trades']}.", "",
         f"כיסוי SEC: {s['sec_coverage'][0]}/{s['sec_coverage'][1]} ענקיות.", "",
         "## ששת החודשים האחרונים בתקופה", ""] + recent
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
