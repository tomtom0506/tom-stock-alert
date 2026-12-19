"""v5.41.0: 🧪 demo (paper) portfolio - valuation in shekels, benchmarks, no guessing."""
import json
import os
import tempfile
from pathlib import Path
import unittest
from datetime import datetime, timezone, timedelta
from unittest import mock

import stock_alerts as sa

DEMO = {"name": "תיק דמו", "start_date": "2026-12-18", "fx_start": 3.0,
        "positions": [
            {"symbol": "MMF-ILS", "name": "כספית", "kind": "mmf", "currency": "ILS", "value_ils": 250.0, "tase_id": 5100169},
            {"symbol": "^GSPC", "name": "S&P 500", "kind": "index", "currency": "USD", "units": 1, "entry_price": 100.0},
            {"symbol": "^TA125.TA", "name": "TA125", "kind": "index", "currency": "ILS", "units": 1, "entry_price": 200.0},
            {"symbol": "LUMI.TA", "name": "לאומי", "kind": "stock", "currency": "ILS", "units": 10, "entry_price": 5.0}],
        "journal": [{"date": "2026-12-19", "action": "open", "text": "פתיחה"}]}
AT_ENTRY = {"^GSPC": 100.0, "^TA125.TA": 200.0, "LUMI.TA": 5.0}


class TestValue(unittest.TestCase):
    def test_day0_is_zero(self):
        v = sa.value_demo(DEMO, AT_ENTRY, 3.0)
        self.assertEqual(v["return_pct"], 0.0)
        self.assertEqual(v["base_ils"], 250 + 300 + 200 + 50)

    def test_usd_converted_and_fx_effect_shown(self):
        v = sa.value_demo(DEMO, AT_ENTRY, 3.3)                     # dollar +10%, prices flat
        spx = next(r for r in v["rows"] if r["symbol"] == "^GSPC")
        self.assertAlmostEqual(spx["value_ils"], 330.0)
        self.assertEqual(spx["price_change_pct"], 0.0)
        self.assertEqual(spx["change_pct"], 10.0)
        self.assertEqual(v["spx_ils_pct"], 10.0)
        self.assertEqual(v["spx_usd_pct"], 0.0)
        self.assertEqual(v["fx_change_pct"], 10.0)

    def test_benchmarks_and_weights(self):
        v = sa.value_demo(DEMO, {"^GSPC": 110.0, "^TA125.TA": 190.0, "LUMI.TA": 6.0}, 3.0)
        self.assertEqual(v["spx_usd_pct"], 10.0)
        self.assertEqual(v["ta125_pct"], -5.0)
        self.assertAlmostEqual(sum(r["weight_pct"] for r in v["rows"]), 100.0, delta=0.3)

    def test_missing_quote_or_fx_no_guess(self):
        self.assertIsNone(sa.value_demo(DEMO, {**AT_ENTRY, "LUMI.TA": None}, 3.0))
        self.assertIsNone(sa.value_demo(DEMO, AT_ENTRY, None))

    def test_mmf_flat_until_priced(self):
        v = sa.value_demo(DEMO, AT_ENTRY, 3.0)
        mmf = v["rows"][0]
        self.assertEqual((mmf["value_ils"], mmf["priced"]), (250.0, False))
        v = sa.value_demo(DEMO, AT_ENTRY, 3.0, mmf_factor=1.01)
        self.assertEqual((v["rows"][0]["value_ils"], v["rows"][0]["priced"]), (252.5, True))


class TestUpdate(unittest.TestCase):
    def run_with(self, store, quotes, now):
        def fake(t):
            if t == "ILS=X":
                return 3.0, 3.0
            q = quotes[t]
            return (q * 100 if t == "LUMI.TA" else q), None        # Yahoo: TASE stocks in agorot, indices in points
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "demo.json"
            json.dump(DEMO, open(f, "w", encoding="utf-8"), ensure_ascii=False)
            with mock.patch.object(sa, "DEMO_PORTFOLIO_FILE", f), mock.patch.object(sa, "get_price_and_prev_close", side_effect=fake):
                sa.update_demo_portfolio(store, now=now)

    def test_agorot_and_points(self):
        store, now = {}, datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
        self.run_with(store, AT_ENTRY, now)
        d = store["demo_portfolio"]
        self.assertEqual((d["status"], d["return_pct"]), ("ok", 0.0))  # LUMI /100, TA125 not
        self.assertEqual(d["journal"][0]["action"], "open")

    def test_daily_log_one_row_per_day(self):
        store, now = {}, datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
        self.run_with(store, AT_ENTRY, now)
        self.run_with(store, {**AT_ENTRY, "^GSPC": 101.0}, now + timedelta(hours=1))
        self.run_with(store, {**AT_ENTRY, "^GSPC": 102.0}, now + timedelta(days=1))
        log = store["demo_portfolio"]["daily_log"]
        self.assertEqual([e["date"] for e in log], ["2026-12-21", "2026-12-22"])
        self.assertEqual(log[0]["spx_ils_pct"], 1.0)              # today's row updated, not duplicated

    def test_missing_quote_keeps_last_valuation(self):
        store, now = {}, datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
        self.run_with(store, {**AT_ENTRY, "^GSPC": 110.0}, now)
        self.run_with(store, {**AT_ENTRY, "^GSPC": None}, now + timedelta(hours=1))
        d = store["demo_portfolio"]
        self.assertEqual(d["status"], "partial")
        self.assertEqual(d["spx_usd_pct"], 10.0)

    def test_mmf_uses_tase_price_anchor(self):
        store = {"tase_funds": {"prices": {"5100169": {"price": 100.0, "rates_as_of": "2026-12-21"}}}}
        now = datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
        self.run_with(store, AT_ENTRY, now)
        store["tase_funds"]["prices"]["5100169"]["price"] = 102.0
        self.run_with(store, AT_ENTRY, now + timedelta(days=1))
        self.assertEqual(store["demo_portfolio"]["rows"][0]["value_ils"], 255.0)

    def test_real_file_is_consistent(self):
        demo = json.load(open(sa.DEMO_PORTFOLIO_FILE, encoding="utf-8"))
        v = sa.value_demo(demo, {p["symbol"]: p["entry_price"] for p in demo["positions"] if p["kind"] != "mmf"}, demo["fx_start"])
        self.assertEqual(v["return_pct"], 0.0)
        self.assertAlmostEqual(v["base_ils"], 1_000_000, delta=5_000)   # file units were sized at ~3.31 ₪/$
        self.assertEqual(demo["journal"][0]["action"], "open")


if __name__ == "__main__":
    unittest.main()
