"""Unit tests for the 20.11.2026 core-rule research scripts (research/ only, offline,
synthetic data - no network). Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import breadth_lowvol_research as B  # noqa: E402
import strong_stocks_research as S  # noqa: E402
import leverage_exposure_research as L  # noqa: E402
import leverage_1950_research as L50  # noqa: E402
import january_losers_research as J  # noqa: E402
import megacap_dip_research as M  # noqa: E402
import tase_ipo_research as T  # noqa: E402
import tase_data_probe as P  # noqa: E402
import megacap_cheap_pe_research as C  # noqa: E402


def bdays(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


class ThrustEvents(unittest.TestCase):
    def test_fast_thrust_is_one_event(self):
        d = bdays(8)
        b = pd.Series([0.5, 0.15, 0.3, 0.55, 0.6, 0.45, 0.55, 0.6], index=d)
        self.assertEqual(B.thrust_events(b), [d[3]])

    def test_new_low_rearms(self):
        d = bdays(8)
        b = pd.Series([0.15, 0.55, 0.3, 0.1, 0.4, 0.52, 0.6, 0.6], index=d)
        self.assertEqual(B.thrust_events(b), [d[1], d[5]])

    def test_slow_recovery_is_not_a_thrust(self):
        d = bdays(13)
        vals = [0.15] + [0.3] * 10 + [0.55, 0.6]       # low 11 trading days before the high
        self.assertEqual(B.thrust_events(pd.Series(vals, index=d)), [])

    def test_exactly_ten_days_counts(self):
        d = bdays(12)
        vals = [0.15] + [0.3] * 9 + [0.55, 0.6]        # high exactly 10 days after the low
        self.assertEqual(B.thrust_events(pd.Series(vals, index=d)), [d[10]])

    def test_nan_breadth_ignored(self):
        d = bdays(4)
        b = pd.Series([np.nan, 0.1, np.nan, 0.6], index=d)
        self.assertEqual(B.thrust_events(b), [d[3]])


class Breadth(unittest.TestCase):
    def test_breadth_counts_members_only(self):
        d = bdays(60)
        up = pd.Series(np.linspace(10, 20, 60), index=d)
        down = pd.Series(np.linspace(20, 10, 60), index=d)
        adj = pd.DataFrame({"A": up, "B": up, "C": down})
        member = pd.DataFrame(True, index=d, columns=adj.columns)
        member["B"] = False
        b, n = B.breadth_series(adj, member, sma_days=50, min_names=2)
        self.assertAlmostEqual(b.iloc[-1], 0.5)
        self.assertEqual(int(n.iloc[-1]), 2)
        self.assertTrue(np.isnan(b.iloc[10]))           # no 50-day average yet

    def test_min_names(self):
        d = bdays(60)
        adj = pd.DataFrame({"A": np.linspace(10, 20, 60)}, index=d)
        b, _ = B.breadth_series(adj, pd.DataFrame(True, index=d, columns=["A"]), sma_days=50, min_names=2)
        self.assertTrue(b.isna().all())


class Membership(unittest.TestCase):
    def test_point_in_time(self):
        rows = [(pd.Timestamp("2020-01-01"), {"A", "B"}), (pd.Timestamp("2020-01-08"), {"A", "C"})]
        d = bdays(10, "2020-01-01")
        m = B.membership_matrix(rows, d, ["A", "B", "C"])
        self.assertTrue(m.loc["2020-01-07", "B"])
        self.assertFalse(m.loc["2020-01-08", "B"])
        self.assertTrue(m.loc["2020-01-08", "C"])
        self.assertFalse(m.loc["2020-01-07", "C"])


class Costs(unittest.TestCase):
    def test_minimum_commission(self):
        self.assertAlmostEqual(B.trade_cost(1000, B.ETF), 8 + 0.5)

    def test_percentage_commission_and_stock_slippage(self):
        self.assertAlmostEqual(B.trade_cost(-100_000, "AAPL"), 100 + 100)

    def test_small_trade_skipped_but_closing_not(self):
        pos = {B.CASH: 0.0, "A": 100.0, "B": 10_000.0}
        tr = B.rebalance(pos, {"B": 10_100.0})           # +$100 on B is below MIN_TRADE
        self.assertEqual([t["asset"] for t in tr], ["A"])  # A ($100) is still closed
        self.assertNotIn("A", pos)
        self.assertEqual(pos["B"], 10_000.0)


class Simulator(unittest.TestCase):
    def setUp(self):
        self.d = bdays(5)
        self.rets = pd.DataFrame({B.ETF: [0.0, 0.01, 0.01, 0.01, 0.01], B.CASH: 0.0}, index=self.d)

    def test_executes_next_day_at_close(self):
        eq, trades, n = B.simulate({self.d[0]: {B.ETF: 1.0}}, self.rets, self.d[0], self.d[-1], initial=100_000)
        self.assertEqual(trades[0]["date"], self.d[1].strftime("%Y-%m-%d"))
        self.assertAlmostEqual(eq.iloc[1], 100_000 - B.trade_cost(100_000, B.ETF))  # day-1 return missed
        self.assertAlmostEqual(eq.iloc[-1] / eq.iloc[1], 1 + (1.01 ** 3 - 1) * (1 + 150 / (100_000 - 150)), places=4)
        self.assertEqual(n, 1)

    def test_nan_return_held_flat(self):
        r = self.rets.copy()
        r["X"] = [0.0, 0.0, np.nan, 0.1, 0.0]
        eq, _, _ = B.simulate({self.d[0]: {"X": 1.0}}, r, self.d[0], self.d[-1], initial=10_000)
        self.assertTrue(np.isfinite(eq).all())

    def test_underscore_keys_ignored(self):
        eq, trades, _ = B.simulate({self.d[0]: {B.ETF: 1.0, "_m": "2020-01"}}, self.rets, self.d[0], self.d[-1])
        self.assertEqual([t["asset"] for t in trades], [B.ETF])


class Metrics(unittest.TestCase):
    def test_max_drawdown(self):
        d = bdays(4)
        m = B.metrics(pd.Series([100, 120, 90, 130], index=d), pd.Series(0.0, index=d))
        self.assertAlmostEqual(m["max_dd"], -0.25)


class Targets(unittest.TestCase):
    def test_baseline_and_thrust(self):
        d = bdays(6)
        above = pd.Series([True, False, False, False, False, False], index=d, dtype=object)
        base = B.baseline_targets(above, d)
        self.assertEqual(base[d[0]], {B.ETF: 1.0})
        self.assertEqual(base[d[2]], {B.ETF: B.REDUCED})
        th = B.thrust_targets(above, d, [d[2]], hold=2)
        self.assertEqual([th[x][B.ETF] for x in d], [1.0, 0.5, 1.0, 1.0, 0.5, 0.5])

    def test_orders_only_on_change(self):
        d = bdays(5)
        tg = {x: {B.ETF: 1.0} for x in d}
        tg[d[3]] = {B.ETF: 0.5}
        self.assertEqual(sorted(B.orders_from_targets(tg, d[0], d[-1])), [d[0], d[3], d[4]])

    def test_lowvol_pick_members_only(self):
        vol = pd.Series({"A": 0.01, "B": 0.005, "C": 0.02, "D": np.nan})
        mem = pd.Series({"A": True, "B": False, "C": True, "D": True})
        self.assertEqual(B.lowvol_pick(vol, mem, n=2), ["A", "C"])

    def test_lowvol_monthly_reselect(self):
        d = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
        above = pd.Series([True, False, False, False], index=d, dtype=object)
        vol = pd.DataFrame({"A": [0.01, 0.01, 0.03, 0.03], "B": [0.02, 0.02, 0.01, 0.01]}, index=d)
        mem = pd.DataFrame(True, index=d, columns=["A", "B"])
        tg = B.lowvol_targets(above, d, vol, mem, n=1)
        self.assertEqual(tg[d[0]], {B.ETF: 1.0})
        self.assertIn("A", tg[d[1]])
        self.assertIn("B", tg[d[2]])                    # new month -> re-picked
        self.assertEqual(tg[d[2]], tg[d[3]])           # same month -> no new order
        self.assertEqual(len(B.orders_from_targets(tg, d[0], d[-1])), 3)


class Verdicts(unittest.TestCase):
    def test_h1_needs_return_and_no_bigger_dd(self):
        base = {"cagr": 0.08, "max_dd": -0.30}
        self.assertTrue(B.verdict_h1({"cagr": 0.09, "max_dd": -0.30}, base))
        self.assertFalse(B.verdict_h1({"cagr": 0.09, "max_dd": -0.31}, base))
        self.assertFalse(B.verdict_h1({"cagr": 0.08, "max_dd": -0.20}, base))

    def test_h2_allows_two_points_dd(self):
        base = {"cagr": 0.08, "max_dd": -0.30}
        self.assertTrue(B.verdict_h2({"cagr": 0.081, "max_dd": -0.32}, base))
        self.assertFalse(B.verdict_h2({"cagr": 0.081, "max_dd": -0.3201}, base))

    def test_h3_bar(self):
        spy = {"cagr": 0.08, "max_dd": -0.50}
        good = {"cagr": 0.10, "max_dd": -0.55, "trades_per_month": 2.0}
        self.assertTrue(S.verdict(good, spy))
        self.assertFalse(S.verdict({**good, "cagr": 0.0999}, spy))
        self.assertFalse(S.verdict({**good, "max_dd": -0.551}, spy))
        self.assertFalse(S.verdict({**good, "trades_per_month": 2.01}, spy))


class StrongStocks(unittest.TestCase):
    def test_buffer_keeps_until_out_of_top45(self):
        ranked = [f"T{i}" for i in range(60)]
        keep, new = S.select_with_buffer(ranked, {"T40", "T50", "T2"})
        self.assertEqual(keep, ["T2", "T40"])
        self.assertNotIn("T50", keep + new)
        self.assertEqual(len(keep) + len(new), 15)
        self.assertEqual(new[:3], ["T0", "T1", "T3"])

    def test_profitability_only_from_2010(self):
        mom = pd.Series({"A": 0.5, "B": 0.4, "C": 0.3})
        mem = pd.Series(True, index=mom.index)
        prof = lambda t, d: t != "A"  # noqa: E731
        self.assertEqual(S.ranked_eligible_at(pd.Timestamp("2005-01-31"), mom, mem, prof), ["A", "B", "C"])
        self.assertEqual(S.ranked_eligible_at(pd.Timestamp("2015-01-30"), mom, mem, prof), ["B", "C"])

    def test_momentum_skips_last_month(self):
        d = bdays(300)
        px = pd.DataFrame({"A": np.r_[np.full(279, 100.0), np.full(21, 200.0)]}, index=d)
        px.iloc[300 - 1 - 252, 0] = 50.0
        m = S.momentum_12_1(px)
        self.assertAlmostEqual(m["A"].iloc[-1], 100 / 50 - 1)   # last-month jump ignored

    def test_exposure_variant_scales_on_switch_and_trades(self):
        d = pd.bdate_range("2020-01-01", "2020-03-31")
        above = pd.Series(True, index=d, dtype=object)
        above[d >= "2020-02-10"] = False
        tickers = [f"T{i}" for i in range(20)]
        rank_fn = lambda day: tickers  # noqa: E731
        orders, log = S.build_orders(d, d[0], d[-1], rank_fn, above)
        kinds = [getattr(orders[x], "kind") for x in sorted(orders)]
        self.assertEqual(kinds, ["select", "scale", "select", "select"])
        rets = pd.DataFrame(0.0, index=d, columns=tickers + [B.ETF, B.CASH])
        eq, trades, _ = B.simulate(orders, rets, d[0], d[-1], initial=100_000)
        held = [t for t in trades if t["kind"] == "select"]
        self.assertEqual(len(held), 15)                 # bought once, never re-traded (same ranking)
        self.assertEqual(sum(t["kind"] == "scale" for t in trades), 15)
        self.assertGreater(eq.iloc[-1], 0)
        self.assertEqual(log[0]["held"], 15)

    def test_month_ends(self):
        d = pd.bdate_range("2020-01-01", "2020-03-31")
        self.assertEqual(sorted(S.month_ends(d)), [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28"),
                                                   pd.Timestamp("2020-03-31")])


class EndToEndSynthetic(unittest.TestCase):
    """Whole H1/H2 pipeline on random prices: runs, no NaN, report renders."""
    def test_pipeline(self):
        rng = np.random.default_rng(0)
        d = pd.bdate_range("2000-01-03", "2002-12-31")
        tick = [f"S{i}" for i in range(40)]
        adj = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(d), 40)), axis=0)), index=d, columns=tick)
        gspc = adj.mean(axis=1)
        member = pd.DataFrame(True, index=d, columns=tick)
        rets, _ = B.clean_returns(adj)
        rets[B.ETF] = gspc.pct_change()
        rets[B.CASH] = 0.0001
        above = B.regime_above(gspc)
        breadth, _ = B.breadth_series(adj, member, min_names=10)
        ev = B.thrust_events(breadth)
        vol = rets.drop(columns=[B.ETF, B.CASH]).rolling(60, min_periods=60).std()
        start, end = pd.Timestamp("2000-11-20"), d[-1]
        res = {}
        for name, tg in {"baseline": B.baseline_targets(above, d), "h1_breadth_thrust": B.thrust_targets(above, d, ev),
                         "h2_lowvol": B.lowvol_targets(above, d, vol, member),
                         "spy_buy_hold": {x: {B.ETF: 1.0} for x in d}}.items():
            eq, tr, n = B.simulate(B.orders_from_targets(tg, start, end), rets, start, end)
            self.assertTrue(np.isfinite(eq).all(), name)
            m = B.metrics(eq, rets[B.CASH])
            m.update({"trades": len(tr), "rebalances": n, "costs": 0.0, "decades": B.decade_table(eq, rets[B.CASH])})
            res[name] = m
        md = B.render_md({"run": "test", "period": ["a", "b"], "results": res, "h1_pass": False, "h2_pass": False,
                          "h1_events": [], "h1_unconditional_fwd": {63: 0.01, 126: 0.02},
                          "member_price_coverage_by_year": {}, "bad_daily_returns_masked": 0,
                          "tickers_ever": 40, "tickers_with_prices": 40})
        self.assertIn("השערה 1", md)


class LeverageExposure(unittest.TestCase):
    def test_synthetic_2x(self):
        d = bdays(3)
        r = L.synthetic_2x(pd.Series([0.01, -0.02, 0.0], index=d), pd.Series(0.0001, index=d), fee_annual=0.0252)
        np.testing.assert_allclose(r.values, [0.02 - 0.0001 - 0.0001, -0.04 - 0.0002, -0.0002])

    def test_splice_uses_real_from_first_day(self):
        d = bdays(4)
        real = pd.Series([np.nan, np.nan, 0.05, 0.06], index=d)
        synth = pd.Series([0.1, 0.2, 0.3, 0.4], index=d)
        self.assertEqual(L.splice(real, synth).tolist(), [0.1, 0.2, 0.05, 0.06])

    def test_targets_and_monthly_rebalance(self):
        d = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
        above = pd.Series([True, True, True, False], index=d, dtype=object)
        tg = L.leverage_targets(above, d)
        self.assertEqual(tg[d[0]][L.LEV], 0.5)
        self.assertEqual(tg[d[3]], {B.ETF: B.REDUCED})
        self.assertEqual(sorted(B.orders_from_targets(tg, d[0], d[-1])), [d[0], d[2], d[3]])

    def test_sso_gets_etf_slippage(self):
        self.assertAlmostEqual(B.trade_cost(100_000, L.LEV), 100 + 50)

    def test_verdict(self):
        spy = {"cagr": 0.08, "max_dd": -0.55}
        self.assertTrue(L.verdict({"cagr": 0.10, "max_dd": -0.55}, spy))
        self.assertFalse(L.verdict({"cagr": 0.0999, "max_dd": -0.40}, spy))
        self.assertFalse(L.verdict({"cagr": 0.12, "max_dd": -0.551}, spy))

    def test_leverage_simulation(self):
        d = bdays(6)
        rets = pd.DataFrame({B.ETF: 0.01, L.LEV: 0.02, B.CASH: 0.0}, index=d)
        above = pd.Series(True, index=d, dtype=object)
        eq, trades, _ = B.simulate(B.orders_from_targets(L.leverage_targets(above, d), d[0], d[-1]),
                                   rets, d[0], d[-1], initial=100_000)
        self.assertAlmostEqual(eq.iloc[2] / eq.iloc[1], 1.015, places=3)   # 150% exposure
        self.assertEqual(sorted(t["asset"] for t in trades), [B.ETF, L.LEV])


class Leverage1950(unittest.TestCase):
    def test_window_starts_after_first_tbill_day(self):
        irx = pd.Series([3.0, 3.1], index=pd.DatetimeIndex(["1960-01-04", "1960-01-05"]))
        self.assertEqual(L50.window_start(irx), pd.Timestamp("1960-01-05"))
        irx2 = pd.Series([1.0], index=pd.DatetimeIndex(["1940-01-02"]))
        self.assertEqual(L50.window_start(irx2), pd.Timestamp("1950-01-01"))

    def test_dividend_added_to_index_and_doubled_in_2x(self):
        d = bdays(3)
        g = pd.Series([100.0, 101.0, 101.0], index=d)
        irx = pd.Series(0.0, index=d)
        rets, _ = L50.build_returns(g, irx, 0.0252)
        self.assertAlmostEqual(rets[B.ETF].iloc[2], 0.0001)
        self.assertAlmostEqual(rets[L.LEV].iloc[2], 0.0002 - 0.0089 / 252)

    def test_run_variant_on_synthetic_prices(self):
        rng = np.random.default_rng(3)
        d = pd.bdate_range("1958-01-01", "1965-12-31")
        g = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(d)))), index=d)
        irx = pd.Series(3.0, index=d)
        res, curves = L50.run_variant(g, irx, pd.Timestamp("1960-01-04"), d[-1], 0.035)
        for k in ("h4_leverage", "baseline", "index_buy_hold"):
            self.assertTrue(np.isfinite(curves[k]).all())
            self.assertIn("1960s", res[k]["decades"])
        md = L50.render_md({"period": ["a", "b"], "dividend_assumed": 0.035, "results": res,
                            "results_price_only": res, "pass": False, "pass_price_only": False})
        self.assertIn("1960s", md)


class JanuaryLosers(unittest.TestCase):
    def setUp(self):
        self.d = pd.bdate_range("2019-12-01", "2021-02-15")

    def test_key_days(self):
        base, rank, entry, exit_ = J.key_days(self.d, 2020)
        self.assertEqual(base, pd.Timestamp("2019-12-31"))
        self.assertEqual(entry, pd.Timestamp("2020-12-30"))
        self.assertEqual(rank, pd.Timestamp("2020-12-29"))
        self.assertEqual(exit_, pd.Timestamp("2021-01-29"))
        self.assertIsNone(J.key_days(self.d, 2021))

    def test_pick_losers_filters(self):
        d = pd.DatetimeIndex(["2019-12-31", "2020-12-29", "2020-12-30"])
        adj = pd.DataFrame({"A": [100, 50, 50], "B": [100, 40, 40], "C": [100, 10, 10],
                            "D": [100, 20, np.nan], "E": [100, 30, 30]}, index=d, dtype=float)
        close = adj.copy()
        close["C"] = 4.0                                     # under $5
        mem = pd.Series({"A": True, "B": True, "C": True, "D": True, "E": False})
        t, ytd = J.pick_losers(adj, close, mem, d[0], d[1], d[2], n=2)
        self.assertEqual(t, ["B", "A"])                     # C (price), D (no entry px), E (not member) excluded
        self.assertAlmostEqual(ytd["B"], -0.6)

    def test_basket_return_missing_exit(self):
        d = bdays(4)
        adj = pd.DataFrame({"A": [10, 11, 12, 13.0], "B": [10, 9, np.nan, np.nan]}, index=d)
        avg, each = J.basket_return(adj, ["A", "B"], d[0], d[-1])
        self.assertAlmostEqual(each[0], 0.3)
        self.assertAlmostEqual(each[1], -0.1)
        self.assertAlmostEqual(avg, 0.1)

    def test_round_trip_cost(self):
        # $5,000 per stock: 8/5000 = 0.16% + 0.10% slip per side; SPY 0.10% + 0.05% per side
        self.assertAlmostEqual(J.round_trip_cost(20), 2 * 0.0026 + 2 * 0.0015)

    def test_summary_and_verdict(self):
        rows = [{"excess": x} for x in (0.03, 0.02, -0.01, 0.01, 0.0)]
        s = J.summarize(rows)
        self.assertAlmostEqual(s["mean_excess"], 0.01)
        self.assertAlmostEqual(s["hit_rate"], 0.6)
        self.assertTrue(J.verdict(s))
        self.assertFalse(J.verdict(J.summarize(rows + [{"excess": -0.11}])))


class MegacapDip(unittest.TestCase):
    def test_megacaps_point_in_time_and_lookup(self):
        d = pd.bdate_range("2020-01-01", "2020-03-31")
        close = pd.DataFrame({"A": 10.0, "B": 10.0, "C": 10.0}, index=d)
        vol = pd.DataFrame({"A": 100.0, "B": 300.0, "C": 200.0}, index=d)
        vol.loc[d >= "2020-02-01", "A"] = 1000.0           # A becomes the biggest from February
        member = pd.DataFrame(True, index=d, columns=close.columns)
        member["C"] = False
        sets = M.megacap_sets(close, vol, member, n=1, window=10)
        on = M.megacap_lookup(sets)
        self.assertEqual(on(pd.Timestamp("2020-01-31")), [])             # no month end before it yet
        self.assertEqual(on(pd.Timestamp("2020-02-03")), ["B"])          # set of 31.1 (C not a member)
        self.assertEqual(on(pd.Timestamp("2020-03-02")), ["A"])          # set of 28.2

    def test_drawdown(self):
        d = bdays(5)
        c = pd.DataFrame({"A": [100, 120, 90, 96, 130.0]}, index=d)
        dd = M.drawdown_from_high(c, window=3)
        self.assertAlmostEqual(dd["A"].iloc[2], -0.25)

    def _setup(self):
        d = bdays(8)
        adj = pd.DataFrame({"A": [100, 80, 80, 90, 104, 110, 110, 110.0]}, index=d)
        rets = adj.pct_change()
        spy_ret = pd.Series(0.0, index=d)
        dd = pd.DataFrame({"A": [0, -0.2, -0.2, -0.1, 0, 0, 0, 0.0]}, index=d)
        return d, adj, rets, spy_ret, dd

    def test_entry_next_day_and_take_profit(self):
        d, adj, rets, spy_ret, dd = self._setup()
        eq, tr = M.simulate_dips(d, adj, rets, spy_ret, lambda x: ["A"], dd, d[0], d[-1],
                                 lambda day, c, h, k: c, slots=10, tp=0.30, initial=100_000)
        self.assertEqual(tr[0]["entry"], d[2].strftime("%Y-%m-%d"))     # flagged d1, bought d2 at 80
        self.assertEqual(tr[0]["exit"], d[5].strftime("%Y-%m-%d"))      # 104 = +30% on d4, sold d5
        self.assertEqual(tr[0]["reason"], "tp")
        self.assertAlmostEqual(tr[0]["return"], 110 / 80 - 1, places=6)
        self.assertTrue(np.isfinite(eq).all())

    def test_slots_and_time_stop(self):
        d = bdays(6)
        adj = pd.DataFrame({"A": 50.0, "B": 50.0}, index=d)
        dd = pd.DataFrame({"A": -0.3, "B": -0.4}, index=d)
        eq, tr = M.simulate_dips(d, adj, adj.pct_change(), pd.Series(0.0, index=d), lambda x: ["A", "B"], dd,
                                 d[0], d[-1], lambda day, c, h, k: sorted(c, key=lambda t: dd.at[day, t]),
                                 slots=1, max_hold=2, initial=100_000)
        self.assertEqual(tr[0]["ticker"], "B")                           # deepest first, one slot
        self.assertEqual(tr[0]["reason"], "time")

    def test_costs_charged_both_legs(self):
        d, adj, rets, spy_ret, dd = self._setup()
        adj[:] = 80.0
        eq, _ = M.simulate_dips(d, adj, adj.pct_change(), spy_ret, lambda x: ["A"], dd, d[0], d[-1],
                                lambda day, c, h, k: c, slots=10, initial=100_000)
        self.assertAlmostEqual(eq.iloc[-1], 100_000 - B.trade_cost(10_000, "A") - B.trade_cost(10_000, B.ETF))

    def test_placebo_probability(self):
        on = lambda x: ["A", "B"]  # noqa: E731
        never = M.placebo_chooser(on, 0.0, 1)
        always = M.placebo_chooser(on, 1.0, 1)
        self.assertEqual(never(None, [], {}, 0), [])
        self.assertEqual(len(always(None, [], {"A": 1}, 0)), 1)
        self.assertEqual(always(None, [], {"A": 1}, 0), ["B"])

    def test_verdict(self):
        spy = {"cagr": 0.08, "max_dd": -0.5}
        self.assertTrue(M.verdict({"cagr": 0.10, "max_dd": -0.55}, spy, 0.09))
        self.assertFalse(M.verdict({"cagr": 0.10, "max_dd": -0.55}, spy, 0.10))
        self.assertFalse(M.verdict({"cagr": 0.0999, "max_dd": -0.4}, spy, 0.05))
        self.assertFalse(M.verdict({"cagr": 0.12, "max_dd": -0.551}, spy, 0.05))


class TaseIpos(unittest.TestCase):
    def test_symbol(self):
        self.assertEqual(T.yahoo_symbol(" nxsn "), "NXSN.TA")
        self.assertEqual(T.yahoo_symbol("TEVA.TA"), "TEVA.TA")

    def test_entry_on_second_day_and_excess(self):
        d = bdays(10, "2020-03-02")
        px = pd.Series([10, 15, 16, 17, 18, 19, 20, 21, 22, 24.0], index=d)   # listing-day pop skipped
        idx = pd.Series(np.linspace(100, 109, 10), index=d)
        r = T.ipo_returns(px, idx, "2020-03-02", 3)
        self.assertEqual(r["entry"], "2020-03-03")
        self.assertEqual(r["exit"], "2020-03-06")
        self.assertAlmostEqual(r["ret"], 18 / 15 - 1)
        self.assertAlmostEqual(r["excess"], 18 / 15 - 1 - T.round_trip_cost() - (idx.iloc[4] / idx.iloc[1] - 1))
        self.assertTrue(r["complete"])

    def test_delisted_uses_last_price(self):
        d = bdays(6, "2020-03-02")
        px = pd.Series([10, 10, 8, 5, np.nan, np.nan], index=d)
        idx = pd.Series(100.0, index=d)
        r = T.ipo_returns(px, idx, "2020-03-02", 252)
        self.assertFalse(r["complete"])
        self.assertAlmostEqual(r["ret"], -0.5)

    def test_no_data(self):
        d = bdays(3)
        self.assertIsNone(T.ipo_returns(pd.Series([np.nan, np.nan, 5.0], index=d), pd.Series(1.0, index=d), d[0], 1))

    def test_horizon_done(self):
        self.assertTrue(T.horizon_done("2022-01-03", 756, pd.Timestamp("2026-12-01")))
        self.assertFalse(T.horizon_done("2024-06-01", 756, pd.Timestamp("2026-12-01")))

    def test_verdict_needs_more_than_55pct(self):
        rows = [{"year": y, "excess": e} for y, e in [(2015, 0.1), (2016, -0.1), (2017, 0.2), (2018, -0.2),
                                                       (2019, 0.1), (2020, -0.3), (2021, 0.05), (2022, -0.1),
                                                       (2023, 0.1)]]
        ok, share = T.verdict(T.cohort_table(rows))
        self.assertAlmostEqual(share, 5 / 9)
        self.assertTrue(ok)                                # 55.6% > 55%
        rows[-1]["excess"] = -0.1
        self.assertFalse(T.verdict(T.cohort_table(rows))[0])


class TaseProbe(unittest.TestCase):
    def test_matching_flows(self):
        payload = {"data": {"dataflows": [
            {"id": "NR", "name": "Non-resident investment in Israeli equities"},
            {"id": "CPI", "name": "Consumer price index"},
            {"id": "INST", "names": {"he": "החזקות גופים מוסדיים במניות"}}]}}
        flows, total = P.matching_flows(payload)
        self.assertEqual(total, 3)
        self.assertEqual([f["id"] for f in flows], ["NR", "INST"])
        self.assertEqual(P.matching_flows({})[1], 0)


class MegacapCheapPE(unittest.TestCase):
    def test_is_cheap(self):
        hist = [20.0] * 36
        self.assertTrue(C.is_cheap(16.0, hist))                 # exactly 20% below the median
        self.assertFalse(C.is_cheap(16.1, hist))
        self.assertFalse(C.is_cheap(10.0, hist[:35]))           # not enough history
        self.assertFalse(C.is_cheap(-5.0, hist))                # losses never count as cheap
        self.assertTrue(C.is_cheap(15.0, hist + [np.nan, -3.0]))  # bad values ignored

    def test_cheap_by_month_uses_only_past(self):
        me = pd.date_range("2015-01-31", periods=40, freq="ME")
        pe = pd.DataFrame({"A": [20.0] * 39 + [15.0], "B": [20.0] * 40}, index=me)
        sets = {d: ["A", "B"] for d in me}
        picks = C.cheap_by_month(pe, sets)
        self.assertEqual(picks[me[-1]], ["A"])
        self.assertEqual(picks[me[30]], [])                     # < 36 months of history yet
        sets[me[-1]] = ["B"]                                    # A no longer a megacap
        self.assertEqual(C.cheap_by_month(pe, sets)[me[-1]], [])

    def test_monthly_targets(self):
        d = pd.bdate_range("2020-01-29", "2020-02-05")
        picks = {pd.Timestamp("2020-01-31"): ["A", "B"], pd.Timestamp("2020-02-03"): []}
        tg = C.monthly_targets(d, picks)
        self.assertNotIn(d[0], tg)                              # nothing before the first month end
        self.assertEqual(tg[pd.Timestamp("2020-01-31")]["A"], 0.5)
        self.assertEqual(tg[pd.Timestamp("2020-02-03")][B.ETF], 1.0)

    def test_placebo_same_count(self):
        me = pd.Timestamp("2020-01-31")
        p = C.placebo_picks({me: ["A", "B"]}, {me: list("ABCDEFG")}, seed=1)
        self.assertEqual(len(p[me]), 2)
        self.assertTrue(set(p[me]) <= set("ABCDEFG"))
        self.assertEqual(C.placebo_picks({me: []}, {me: ["A"]}, 1)[me], [])

    def test_verdict(self):
        spy = {"cagr": 0.12, "max_dd": -0.34}
        self.assertTrue(C.verdict({"cagr": 0.14, "max_dd": -0.39}, spy, 0.13))
        self.assertFalse(C.verdict({"cagr": 0.14, "max_dd": -0.39}, spy, 0.14))
        self.assertFalse(C.verdict({"cagr": 0.1399, "max_dd": -0.30}, spy, 0.10))


if __name__ == "__main__":
    unittest.main()
