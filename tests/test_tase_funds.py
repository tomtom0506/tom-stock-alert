"""v5.40.0: Israeli fund prices from the TASE Data Hub API - parsing, scaling the
screenshot value by the price change, anchoring, and never guessing on failure."""
import os
import unittest
from datetime import datetime, timezone, timedelta
from unittest import mock

import stock_alerts as sa

ONE = {"mutualFund": {"result": [{"mutualFundId": 5100169, "fundName": "HRL ODEM", "fundLongName": "Harel (4D) Odem",
                                  "purchasePrice": 305.66, "redemptionPrice": 0, "ratesAsOf": "2026-12-10T00:00:00",
                                  "managementFee": 0.2, "trusteeFee": 0.04, "yearToDateReturn": 5.4,
                                  "exposureProfile": "4D"}], "total": 1}}
FUND = {"name": "קרן", "category": "קרן מעורבת", "manual_value_ils": 1000.0, "value_date": "2026-12-04",
        "equity_pct": None, "tase_id": 5100169}


class Resp:
    def __init__(self, code, body=None, text=""):
        self.status_code, self._body, self.text = code, body, text

    def json(self):
        return self._body


class TestParse(unittest.TestCase):
    def test_fields(self):
        r = sa.parse_tase_funds(ONE)[5100169]
        self.assertEqual(r["price"], 305.66)              # purchasePrice when redemptionPrice is 0
        self.assertEqual(r["rates_as_of"], "2026-12-10")
        self.assertEqual(r["fee_pct"], 0.24)
        self.assertEqual(r["exposure_profile"], "4D")

    def test_no_price_or_garbage_dropped(self):
        bad = {"mutualFund": {"result": [{"mutualFundId": 1, "purchasePrice": 0, "redemptionPrice": None},
                                         {"mutualFundId": "x", "purchasePrice": 5}, "junk"]}}
        self.assertEqual(sa.parse_tase_funds(bad), {})
        self.assertEqual(sa.parse_tase_funds(None), {})


class TestApply(unittest.TestCase):
    def setUp(self):
        self.prices = sa.parse_tase_funds(ONE)

    def test_first_fetch_anchors_without_changing_value(self):
        out, anchors = sa.apply_tase_prices([FUND], self.prices, {})
        self.assertEqual(out[0]["manual_value_ils"], 1000.0)
        self.assertEqual(out[0]["price_source"], "tase")
        self.assertEqual(out[0]["value_date"], "2026-12-10")
        self.assertEqual(anchors["5100169"]["price"], 305.66)

    def test_later_price_scales_value(self):
        _, anchors = sa.apply_tase_prices([FUND], self.prices, {})
        later = {5100169: {**self.prices[5100169], "price": 336.226}}     # +10%
        out, _ = sa.apply_tase_prices([FUND], later, anchors)
        self.assertAlmostEqual(out[0]["manual_value_ils"], 1100.0, places=1)

    def test_own_anchor_price_used(self):
        out, _ = sa.apply_tase_prices([{**FUND, "anchor_price": 277.87}], self.prices, {})
        self.assertAlmostEqual(out[0]["manual_value_ils"], 1000 * 305.66 / 277.87, places=1)

    def test_new_screenshot_reanchors(self):
        _, anchors = sa.apply_tase_prices([FUND], self.prices, {"5100169": {"price": 200.0, "value_date": "2026-11-01"}})
        self.assertEqual(anchors["5100169"]["value_date"], "2026-12-04")
        self.assertEqual(anchors["5100169"]["price"], 305.66)

    def test_unpriced_holdings_untouched(self):
        stock = {"ticker": "GOOGL", "quantity": 15}
        plain = {**FUND, "tase_id": None}
        out, _ = sa.apply_tase_prices([stock, plain], self.prices, {})
        self.assertEqual(out, [stock, plain])


class TestUpdate(unittest.TestCase):
    def test_no_key_keeps_screenshot_values(self):
        store = {}
        with mock.patch.dict(os.environ, {"TASE_API_KEY": ""}):
            out = sa.update_tase_fund_prices(store, [FUND])
        self.assertEqual(store["tase_funds"]["status"], "no_key")
        self.assertEqual(out[0]["manual_value_ils"], 1000.0)
        self.assertNotIn("price_source", out[0])

    def test_not_approved_yet(self):
        store = {}
        with mock.patch.dict(os.environ, {"TASE_API_KEY": "k"}), \
             mock.patch.object(sa.requests, "get", return_value=Resp(403, text='{"message":"You cannot consume this service"}')):
            out = sa.update_tase_fund_prices(store, [FUND])
        self.assertEqual(store["tase_funds"]["status"], "no_access")
        self.assertNotIn("price_source", out[0])

    def test_bad_key_and_server_error(self):
        for code, want in ((401, "bad_key"), (500, "error")):
            store = {}
            with mock.patch.dict(os.environ, {"TASE_API_KEY": "k"}), \
                 mock.patch.object(sa.requests, "get", return_value=Resp(code)):
                sa.update_tase_fund_prices(store, [FUND])
            self.assertEqual(store["tase_funds"]["status"], want)

    def test_ok_prices_and_throttle(self):
        store, now = {}, datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
        with mock.patch.dict(os.environ, {"TASE_API_KEY": "k"}), \
             mock.patch.object(sa.requests, "get", return_value=Resp(200, ONE)) as g:
            out = sa.update_tase_fund_prices(store, [FUND], now=now)
            sa.update_tase_fund_prices(store, [FUND], now=now + timedelta(hours=1))
        self.assertEqual(g.call_count, 1)                    # second run within 3h: no new request
        self.assertEqual(store["tase_funds"]["status"], "ok")
        self.assertEqual(out[0]["price_source"], "tase")

    def test_failed_refresh_keeps_last_good_prices(self):
        store, now = {}, datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
        with mock.patch.dict(os.environ, {"TASE_API_KEY": "k"}):
            with mock.patch.object(sa.requests, "get", return_value=Resp(200, ONE)):
                sa.update_tase_fund_prices(store, [FUND], now=now)
            with mock.patch.object(sa.requests, "get", return_value=Resp(500)):
                out = sa.update_tase_fund_prices(store, [FUND], now=now + timedelta(hours=4))
        self.assertEqual(store["tase_funds"]["status"], "error")
        self.assertEqual(out[0]["price_source"], "tase")
        self.assertEqual(out[0]["value_date"], "2026-12-10")  # shows the date of the price it used


class TestAllocation(unittest.TestCase):
    def test_sources_counted(self):
        tase_fund = {**FUND, "price_source": "tase", "value_date": "2026-12-10", "fee_pct": 0.24}
        manual = {"name": "ידני", "category": "קרן כספית", "manual_value_ils": 500.0, "value_date": "2026-12-04", "equity_pct": 0}
        a = sa.build_my_allocation([tase_fund, manual], [], 50)
        self.assertEqual(a["tase_count"], 1)
        self.assertEqual(a["manual_count"], 1)
        self.assertEqual(a["tase_price_date"], "2026-12-10")
        self.assertEqual(a["manual_value_date"], "2026-12-04")
        row = next(r for r in a["rows"] if r["name"] == "קרן")
        self.assertEqual((row["source"], row["fee_pct"]), ("tase", 0.24))


if __name__ == "__main__":
    unittest.main()
