"""v5.39.0: the whole portfolio - stocks at live prices, funds by hand (manual_value_ils).
Concentration is judged against the WHOLE portfolio (ZVRA was flagged ">20%" when only
the stocks were counted; it is 2.8% of everything).
Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stock_alerts as sa  # noqa: E402

HOLDINGS = [
    {"ticker": "ZVRA", "name": "Zevra", "quantity": 675, "category": "מניה בודדת", "equity_pct": 100},
    {"ticker": "XLI", "name": "XLI", "quantity": 30, "category": "קרן סל ענפית", "equity_pct": 100},
    {"ticker": "GONE", "name": "no price now", "quantity": 1, "category": "מניה בודדת", "equity_pct": 100},
    {"name": "כספית", "category": "קרן כספית", "manual_value_ils": 500.0, "value_date": "2026-12-04", "equity_pct": 0},
    {"name": "מחקה", "category": "מחקה מדד", "manual_value_ils": 300.0, "value_date": "2026-12-04", "equity_pct": 100},
    {"name": "לא ידוע", "category": "קרן מעורבת", "manual_value_ils": 100.0, "value_date": "2026-12-04", "equity_pct": None},
]
SNAP = [{"ticker": "ZVRA", "ok": True, "value_ils": 60.0}, {"ticker": "XLI", "ok": True, "value_ils": 40.0},
        {"ticker": "GONE", "ok": False}]


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.a = sa.build_my_allocation(HOLDINGS, SNAP, 50)

    def test_total_and_no_guess_for_unpriced(self):
        self.assertAlmostEqual(self.a["total_ils"], 1000.0)          # GONE has no price -> left out, not guessed
        self.assertNotIn("GONE", [r["ticker"] for r in self.a["rows"]])

    def test_equity_range_and_rule(self):
        self.assertAlmostEqual(self.a["equity_low_pct"], 40.0)       # 60 + 40 + 300 of 1000
        self.assertAlmostEqual(self.a["equity_high_pct"], 50.0)      # + the unknown fund
        self.assertEqual(self.a["exposure_state"], "in")
        self.assertEqual(sa.build_my_allocation(HOLDINGS, SNAP, 100)["exposure_state"], "low")
        self.assertEqual(sa.build_my_allocation(HOLDINGS, SNAP, 30)["exposure_state"], "high")

    def test_concentration_on_the_whole_portfolio(self):
        self.assertAlmostEqual(self.a["top_single"]["pct"], 6.0)     # 60 of 1000, not 60 of 100
        self.assertEqual(self.a["top_single"]["state"], "ok")
        self.assertAlmostEqual(self.a["stocks_pct"], 10.0)
        self.assertAlmostEqual(self.a["money_market_pct"], 50.0)

    def test_manual_rows_carry_their_date(self):
        manual = [r for r in self.a["rows"] if not r["live"]]
        self.assertTrue(all(r["value_date"] == "2026-12-04" for r in manual))
        self.assertEqual(self.a["manual_value_date"], "2026-12-04")

    def test_snapshot_ignores_manual_funds(self):
        # the stock-slice return index must not count funds without a price as 0% days
        from unittest import mock
        with mock.patch.object(sa, "get_price_and_prev_close", side_effect=lambda t: (10.0, 10.0) if t != "ILS=X" else (3.2, 3.2)):
            snap = sa.compute_my_portfolio_snapshot(HOLDINGS)
        self.assertEqual(sorted(r["ticker"] for r in snap["rows"]), ["GONE", "XLI", "ZVRA"])


if __name__ == "__main__":
    unittest.main()
