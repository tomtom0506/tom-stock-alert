"""v5.38.0: "distance from the high" - information only. Giants: the largest S&P 500
companies with a quality score of 60+, most below their 52-week high. Mine: holdings
(then watchlist) by distance from their high, with the >20% concentration flag.
Run: python -m unittest discover -s tests"""
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stock_alerts as sa  # noqa: E402


def fund(n=60):
    return {f"T{i}": {"market_cap": 1e12 - i * 1e9, "quality_score": 30.0 if i == 1 else 80.0, "name": f"Co {i}"}
            for i in range(n)}


def entries(n=60):
    # T0 is 10% below its high, T1 60% (but low quality), T2 50%, T55 70% (outside the 50 largest)
    drops = {0: 0.9, 1: 0.4, 2: 0.5, 55: 0.3}
    return [{"ticker": f"T{i}", "price": 100.0 * drops.get(i, 0.95), "year_high": 100.0, "date": "2026-12-03"}
            for i in range(n)]


class GiantsTest(unittest.TestCase):
    def test_largest_quality_giants_most_below_high(self):
        rows = sa.select_giants_far_from_high(fund(), entries())
        tickers = [r["ticker"] for r in rows]
        self.assertEqual(tickers[0], "T2")             # -50%, the deepest that qualifies
        self.assertNotIn("T1", tickers)                # quality 30 < 60
        self.assertNotIn("T55", tickers)               # not among the 50 largest
        self.assertEqual(len(rows), sa.PEAKS_ROWS)
        self.assertAlmostEqual(rows[0]["from_high_pct"], -50.0)

    def test_move_reason_only_if_the_app_has_one(self):
        ev = [{"ticker": "T2", "date": "2026-10-22", "category_label": "דוח כספי / תחזית", "pct": -7.0},
              {"ticker": "T2", "date": "2026-01-01", "category_label": "ישן", "pct": -8.0}]
        self.assertEqual(sa.move_reason(ev, "T2", "2026-08-01")["label"], "דוח כספי / תחזית")
        self.assertIsNone(sa.move_reason(ev, "T9", "2026-08-01"))


class PeakFactsTest(unittest.TestCase):
    def test_high_date_and_ytd(self):
        idx = pd.bdate_range("2025-11-03", "2026-12-03")
        c = pd.Series(np.linspace(100, 150, len(idx)), index=idx)
        c[pd.Timestamp("2026-06-01")] = 300.0
        f = sa.peak_facts(c, date(2026, 12, 3))
        self.assertEqual(f["high_date"], "2026-06-01")
        last_2025 = float(c[c.index < pd.Timestamp("2026-01-01")].iloc[-1])
        self.assertAlmostEqual(f["ytd_pct"], round((150.0 / last_2025 - 1) * 100, 2))


class MineTest(unittest.TestCase):
    def test_holdings_by_distance_with_concentration(self):
        store = {"fundamentals_cache": {}, "move_events": [], "my_portfolio_review": {"holdings": [
            {"ticker": "ZVRA", "from_high_pct": -34.6, "weight_pct": 22.6, "flags": ["concentrated"]},
            {"ticker": "XLI", "from_high_pct": -8.1, "weight_pct": 17.8, "flags": []},
            {"ticker": "PLTR", "from_high_pct": -12.1, "weight_pct": 12.1, "flags": []}]}}
        today = [{"ticker": "NVDA", "price": 90.0, "year_high": 100.0, "date": "2026-12-03"}]
        idx = pd.bdate_range("2025-11-03", "2026-12-03")
        hist = pd.DataFrame({"Close": np.linspace(100, 110, len(idx))}, index=idx)
        with mock.patch.object(sa, "load_json", return_value=[{"ticker": "NVDA"}]), \
             mock.patch.object(sa.yf, "Ticker") as T:
            T.return_value.history.return_value = hist
            sa.build_peaks_view(store, today)
        mine = store["peaks_view"]["mine"]
        self.assertEqual([m["ticker"] for m in mine], ["XLI", "NVDA", "PLTR", "ZVRA"])   # closest to the high first
        self.assertTrue([m for m in mine if m["ticker"] == "ZVRA"][0]["concentrated"])
        self.assertEqual([m for m in mine if m["ticker"] == "NVDA"][0]["source"], "watchlist")
        self.assertIsNotNone(mine[0]["ytd_pct"])



class AllHoldingsShownTest(unittest.TestCase):
    def test_concentrated_holding_never_cut_off(self):
        holdings = [{"ticker": f"H{i}", "from_high_pct": -5.0 * i, "weight_pct": 10.0, "flags": []} for i in range(6)]
        holdings[-1].update(weight_pct=25.0, flags=["concentrated"])     # farthest from its high AND >20%
        store = {"fundamentals_cache": {}, "move_events": [], "my_portfolio_review": {"holdings": holdings}}
        idx = pd.bdate_range("2025-11-03", "2026-12-03")
        with mock.patch.object(sa, "load_json", return_value=[]), mock.patch.object(sa.yf, "Ticker") as T:
            T.return_value.history.return_value = pd.DataFrame({"Close": np.linspace(100, 110, len(idx))}, index=idx)
            sa.build_peaks_view(store, [])
        mine = store["peaks_view"]["mine"]
        self.assertEqual(len(mine), 6)
        self.assertTrue(mine[-1]["concentrated"])


if __name__ == "__main__":
    unittest.main()
