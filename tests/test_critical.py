import io
import json
import tempfile
import threading
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

from nla import corporate, entry, exits, history, ingest, inputs, ledger, llm_client, models, quality, scorecard, tickertape, universe

def scored(score, model=("p", "m")):
    return {"score": score, "reason": "r", "model": model if score is not None else None}


class Committee(unittest.TestCase):
    def setUp(self):
        for obj, name, value in ((entry, "PACE_SEC", 0), (entry, "RETRY_ALL_WAIT_SEC", 0), (llm_client, "_consecutive_failures", 0), (llm_client, "last_model", None)):
            p = mock.patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_failed_review_is_never_included(self):
        for bull, bear in ((None, None), (95, None), (None, 95)):
            self.assertEqual(entry.decide(scored(bull), scored(bear))[0], "UNREVIEWED")

    def test_average_must_beat_no_edge(self):
        self.assertEqual(entry.decide(scored(70), scored(32))[:2], ("INCLUDED", 51))
        self.assertEqual(entry.decide(scored(60), scored(40))[:2], ("REJECTED", 50))

    def test_unusable_scores(self):
        def rows(**r):
            return json.dumps({s: {"reason": "r", "score": v} for s, v in r.items()})

        for text in ("sorry", "{}", '{"A": 60, "B": 5}', rows(A=60), rows(A=60, C=5), rows(A=60, B=5, C=5), rows(A=60, B=101), rows(A=60, B=True), rows(A=60, B="high")):
            self.assertIsNone(entry._check_scores(text, ["A", "B"])[0], text)
        self.assertEqual(entry._check_scores(rows(B=40, A=60), ["A", "B"])[0]["A"]["score"], 60)
        self.assertIn("missing ['B']", entry._check_scores(rows(A=60), ["A", "B"])[1])

    def run_scoring(self, answer):
        """`answer(n, model)` returns "ok", "bad" (malformed) or "down" for the nth call."""
        calls, lock = [], threading.Lock()

        def fake(prompt, accept=None, only=None, schema=None):
            with lock:
                calls.append(only[1])
                state = answer(len(calls), only[1])
            if state != "ok":
                raise (llm_client.UnusableAnswer if state == "bad" else llm_client.LLMUnavailable)(state)
            symbols = sorted("AB", key=lambda s: prompt.index(f'"symbol":"{s}"'))
            # The first stock listed gets a 10 point bonus, to imitate position bias.
            return json.dumps({s: {"reason": "r", "score": 60 + 10 * (i == 0)} for i, s in enumerate(symbols)})

        with mock.patch.object(llm_client, "complete", fake), mock.patch.object(llm_client, "model_chain", return_value=[("p", "one"), ("p", "two")]):
            return entry.score_all([{"symbol": "A"}, {"symbol": "B"}]), calls

    def test_position_bias_cancels_out(self):
        out, calls = self.run_scoring(lambda n, m: "ok")
        self.assertEqual([s["bull"]["score"] for s in out], [65, 65])
        self.assertEqual(calls, ["one"] * 4)

    def test_partial_scores_are_discarded_when_a_model_fails_midway(self):
        out, _ = self.run_scoring(lambda n, m: "down" if m == "one" and n > 2 else "ok")
        self.assertEqual({s[k]["model"] for s in out for k in ("bull", "bear")}, {("p", "two")})

    def test_one_malformed_answer_is_retried_on_the_same_model(self):
        out, calls = self.run_scoring(lambda n, m: "bad" if n == 1 else "ok")
        self.assertEqual(calls, ["one"] * 5)

    def test_all_down_leaves_no_score(self):
        out, _ = self.run_scoring(lambda n, m: "down")
        self.assertEqual([s["bear"]["score"] for s in out], [None, None])


class LLMClient(unittest.TestCase):
    def setUp(self):
        for name, value in (("_consecutive_failures", 0), ("_free_quota_exhausted", False), ("GEMINI_API_KEY", "SECRET"), ("RETRY_WAIT_SEC", 0)):
            p = mock.patch.object(llm_client, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_gemini_moves_to_next_model_and_hides_key(self):
        bad = mock.Mock(status_code=429, text="quota SECRET")
        good = mock.Mock(status_code=200)
        good.json.return_value = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}
        with mock.patch.object(llm_client.requests, "post", side_effect=[bad, bad, good]) as post:
            self.assertEqual(llm_client._call_gemini("x"), "hi")
        self.assertNotIn("SECRET", post.call_args.args[0])
        with mock.patch.object(llm_client.requests, "post", return_value=bad), mock.patch.object(llm_client, "LLM_PROVIDER", "gemini"):
            with self.assertRaises(llm_client.LLMUnavailable) as ctx:
                llm_client.complete("x")
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_cli_stops_after_quota_and_does_not_leak_other_secrets(self):
        out = json.dumps({"type": "error", "error": {"type": "provider.free-limit", "message": "Free usage limit reached."}})
        with mock.patch.object(llm_client.shutil, "which", return_value="/x/opencode"), mock.patch.object(
            llm_client, "free_models", return_value=["a", "b"]
        ), mock.patch.dict(llm_client.os.environ, {"GEMINI_API_KEY": "SECRET"}), mock.patch.object(
            llm_client.subprocess, "run", return_value=mock.Mock(stdout=out, stderr="")
        ) as run:
            for _ in range(2):
                with self.assertRaises(llm_client.LLMUnavailable):
                    llm_client._call_opencode_cli("x")
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("GEMINI_API_KEY", run.call_args.kwargs["env"])

    def test_cli_text(self):
        out = json.dumps({"type": "text", "part": {"text": '{"score":70}'}})
        self.assertEqual(llm_client._parse_cli_events(out), ('{"score":70}', ""))


class FreeModels(unittest.TestCase):
    def test_filters_and_falls_back(self):
        def m(id, type="chat", price=0, day="2026-01-01"):
            cost = {"text": {"input": {"price": price}, "output": {"price": price}}}
            return {"id": id, "type": type, "cost": cost, "release_date": day, "modalities": {"output": ["text"]}}

        resp = mock.Mock()
        resp.json.return_value = {"data": [m("old"), m("paid", price=1), m("new", day="2026-12-01"), m("judge", type="systemone"), {"id": "x"}]}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(models, "FREE_MODELS_JSON", Path(tmp) / "m.json"):
            with mock.patch.object(models, "_cached", None), mock.patch.object(models.requests, "get", return_value=resp):
                self.assertEqual(models.free_models(), ["new", "old"])
            with mock.patch.object(models, "_cached", None), mock.patch.object(models.requests, "get", side_effect=OSError):
                self.assertEqual(models.free_models(), ["new", "old"])


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        p = mock.patch.object(ledger, "LEDGER_CSV", self.dir / "ledger.csv")
        p.start()
        self.addCleanup(p.stop)

    def write_ledger(self, **over):
        row = dict.fromkeys(ledger.LEDGER_COLUMNS, "")
        row.update(week="2026-W01", entry_date="2026-01-02", symbol="AAA", signal_price=100, status="open", exec_date="2026-01-05", exec_price=100, stop_pct=0.08)
        pd.DataFrame([{**row, **over}]).to_csv(ledger.LEDGER_CSV, index=False)

    def bar(self, day, o, l, c):
        pd.DataFrame([{"symbol": "AAA", "open": o, "low": l, "close": c}]).to_parquet(self.dir / f"{day}.parquet")


class Exits(LedgerCase):
    def test_missed_stop_is_recorded_on_its_real_day(self):
        self.write_ledger()
        self.bar("2026-01-05", 100, 99, 101)
        self.bar("2026-01-06", 95, 90, 91)
        self.bar("2026-01-07", 60, 50, 55)
        self.assertEqual(exits.run_exit_checks("2026-01-07", self.dir)["exited"], 1)
        row = ledger.load_ledger().iloc[0]
        self.assertEqual((row.status, row.exit_date, row.exit_price), ("stopped", "2026-01-06", 92))
        self.assertEqual(exits.run_exit_checks("2026-01-07", self.dir)["exited"], 0)

    def test_gap_down_fills_at_open(self):
        self.write_ledger()
        self.bar("2026-01-05", 100, 99, 101)
        self.bar("2026-01-06", 80, 78, 85)
        exits.run_exit_checks("2026-01-06", self.dir)
        self.assertEqual(ledger.load_ledger().iloc[0].exit_price, 80)

    def test_nothing_after_target_date(self):
        self.write_ledger()
        self.bar("2026-01-05", 100, 99, 101)
        self.bar("2026-01-06", 80, 78, 85)
        self.assertEqual(exits.run_exit_checks("2026-01-05", self.dir)["exited"], 0)


class Inputs(unittest.TestCase):
    CAND = {"symbol": "AAA", "price": 10, "ret_21d": 0.1, "ret_63d": 0.2, "ret_126d": float("nan"), "_gate": {"detail": {"style": "BREAKOUT", "rsi": 70, "ext_pct": 9, "vol_ratio": 2, "dist_52w_high": 0}}}

    def test_total_outage_is_reported_as_missing_not_hidden(self):
        with mock.patch.object(inputs, "refresh_fundamentals", return_value={}), mock.patch.object(inputs, "recent_news", side_effect=ValueError("down")), mock.patch.object(inputs, "yahoo_profile", return_value={}):
            packet, sector = inputs.build_packet(self.CAND, "-", None, None, None, {})
        self.assertEqual(sector, "-")
        for name in ("sector", "sector_strength", "market_trend", "fundamentals", "news_last_30_days", "trading_activity"):
            self.assertIn(name, packet["missing_data"])
        self.assertNotIn("NaN", json.dumps(packet))

    def test_yahoo_units_and_gaps(self):
        info = {"debtToEquity": 23.05, "earningsGrowth": -0.568, "priceToBook": 7.123, "beta": None}
        self.assertEqual(inputs.summarise_yahoo(info), {"debt_to_equity": 0.23, "latest_quarter_profit_growth_yoy_pct": -56.8, "price_to_book": 7.12})

    def test_similar_company_is_never_used(self):
        resp = mock.Mock()
        resp.json.return_value = {"success": True, "data": {"stocks": [{"type": "stock", "ticker": "OTHER", "match": "PARTIAL"}]}}
        with mock.patch.object(tickertape.requests, "get", return_value=resp):
            self.assertIsNone(tickertape._search("AAA"))


class SplitCase(LedgerCase):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(corporate, "ADJUSTMENTS_CSV", self.dir / "adj.csv")
        p.start()
        self.addCleanup(p.stop)

    def split(self, day="2026-01-06", factor=0.5):
        pd.DataFrame([{"symbol": "AAA", "ex_date": day, "factor": factor, "source": "t"}]).to_csv(corporate.ADJUSTMENTS_CSV, index=False)


class Splits(SplitCase):
    def test_split_does_not_trigger_stop_but_later_fall_does(self):
        self.write_ledger()
        self.split()
        self.bar("2026-01-05", 100, 99, 101)
        self.bar("2026-01-06", 50, 49, 51)
        self.assertEqual(exits.run_exit_checks("2026-01-06", self.dir)["exited"], 0)
        self.bar("2026-01-07", 47, 45, 46)
        exits.run_exit_checks("2026-01-07", self.dir)
        self.assertEqual(ledger.load_ledger().iloc[0].exit_price, 92)

    def test_history_adjusted_once_and_only_if_jump_is_present(self):
        self.split()
        raw = pd.DataFrame({"symbol": "AAA", "date": ["2026-01-05", "2026-01-06"], "close": [100, 51]})
        self.assertEqual(list(corporate.adjust_history(raw).close), [50, 51])
        done = raw.assign(close=[50.0, 51.0])
        self.assertEqual(list(corporate.adjust_history(done).close), [50, 51])

    def test_detection(self):
        def row(symbol, open_, prev):
            return {"symbol": symbol, "open": open_, "prev_close": prev, "close": open_, "volume": 100}

        pd.DataFrame([row("SPLIT", 50.2, 100), row("CRASH", 80, 100), row("BONUS", 80, 100), row("CALM", 99, 100)]).to_parquet(self.dir / "2026-01-06.parquet")
        with mock.patch.object(corporate, "PRICE_DIR", self.dir), mock.patch.object(corporate, "_yahoo_lists_split", side_effect=lambda s, d: s == "BONUS"):
            self.assertEqual(len(corporate.detect_adjustments()), 2)
            self.assertEqual(corporate.detect_adjustments(), [])
        found = corporate.load_adjustments().set_index("symbol")["factor"].to_dict()
        self.assertEqual(found, {"SPLIT": 0.5, "BONUS": 0.8})
        volume = corporate.adjust_volume(pd.DataFrame({"symbol": ["SPLIT", "CALM"], "volume": [100, 100]}), "2026-01-05").volume
        self.assertEqual(list(volume), [200, 100])


class TrendBreak(LedgerCase):
    def test_works_from_the_first_days_of_holding(self):
        days = [d.date() for d in pd.bdate_range(end="2026-01-05", periods=80)]
        later = [date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8)]
        hist = pd.DataFrame({"symbol": "AAA", "date": days + later, "close": [100.0] * 80 + [97.0, 97.0, 97.0]})
        self.write_ledger()
        for d in ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"):
            self.bar(d, 97, 96, 97)
        with mock.patch("nla.history.load_close_history", return_value=hist):
            self.assertEqual(exits.run_exit_checks("2026-01-08", self.dir)["trend_break"], 1)
        self.assertEqual(ledger.load_ledger().iloc[0].exit_date, "2026-01-07")


class Pullback(unittest.TestCase):
    def test_pullback_needs_a_recent_low_near_the_average(self):
        closes = [100 + i * 0.5 + (i % 3) for i in range(150)] + [172, 171, 173]
        hist = pd.DataFrame({"symbol": "AAA", "date": pd.bdate_range("2026-01-01", periods=len(closes)), "close": closes})
        self.assertEqual(entry.technical_gate(hist, "AAA", 1.0, [170.0])["detail"]["style"], "PULLBACK")
        self.assertEqual(entry.technical_gate(hist, "AAA", 1.0, [185.0])["detail"]["style"], "")
        self.assertEqual(entry.technical_gate(hist, "AAA", 1.0, None)["detail"]["style"], "")


class Quality(unittest.TestCase):
    def test_better_companies_score_higher(self):
        df = pd.DataFrame({"sector": "X", "roce": [5, 15, 30], "pe": [60, 20, 10], "debt_to_equity": [2, 1, -1]})
        out = quality._sector_relative_scores(df)
        self.assertEqual(list(out["roce_pct"].rank()), [1, 2, 3])
        self.assertEqual(list(out["pe_pct"].rank()), [1, 2, 3])
        self.assertTrue(pd.isna(quality._sector_relative_scores(pd.concat([df, df.head(1)]))["debt_to_equity_pct"].iloc[2]))


class Holidays(unittest.TestCase):
    def test_repeated_day_is_dropped(self):
        rows = [{"symbol": f"S{i}", "date": date(2026, 1, d), "close": i + (0 if d == 3 else d - 1 if d == 2 else d)} for i in range(1, 121) for d in (1, 2, 4)]
        repeat = [{"symbol": f"S{i}", "date": date(2026, 1, 5), "close": i + 4} for i in range(1, 121)]
        out = history.drop_non_sessions(pd.DataFrame(rows + repeat))
        self.assertNotIn(date(2026, 1, 5), set(out.date))
        self.assertIn(date(2026, 1, 4), set(out.date))


class Etfs(unittest.TestCase):
    def test_etfs_never_enter_the_universe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for d in (22, 23, 24):
                pd.DataFrame({"symbol": ["AAA", "GOLDBEES"], "close": 100.0, "volume": 9000000}).to_parquet(tmp / f"2026-12-{d}.parquet")
            with mock.patch.multiple(universe, PRICE_DIR=tmp, LIQUID_UNIVERSE_CSV=tmp / "u.csv", UNIVERSE_HISTORY_DIR=tmp / "h", ETF_CSV=tmp / "etf.csv"):
                universe.build_liquid_universe()  # written before the list existed
                pd.DataFrame({"symbol": ["GOLDBEES"]}).to_csv(universe.ETF_CSV, index=False)
                self.assertEqual(universe.load_active_symbols(), ["AAA"])
                self.assertEqual(list(universe.build_liquid_universe().symbol), ["AAA"])

    def test_bad_download_keeps_saved_list(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(universe, "ETF_CSV", Path(tmp) / "etf.csv"):
            pd.DataFrame({"symbol": ["GOLDBEES"]}).to_csv(universe.ETF_CSV, index=False)
            with mock.patch.object(universe.requests, "get", return_value=mock.Mock(content=b"<html>blocked</html>")):
                self.assertFalse(universe.refresh_etfs())
            self.assertEqual(universe.load_etfs(), {"GOLDBEES"})


class PortfolioLimits(unittest.TestCase):
    def test_limits(self):
        held = pd.DataFrame([{"symbol": f"H{i}", "sector": "Tech" if i < 5 else f"S{i}", "status": "open"} for i in range(18)] + [{"symbol": "OLD", "sector": "Tech", "status": "stopped"}])
        new = [{"symbol": s, "sector": sec, "momentum_score": m} for s, sec, m in (("LOW", "X", 1), ("H1", "Tech", 99), ("T1", "Tech", 98), ("T2", "Tech", 97), ("OLD", "Y", 96))]
        new.sort(key=lambda e: -e["momentum_score"])
        kept, skipped = ledger.apply_portfolio_limits(new, held)
        self.assertEqual([e["symbol"] for e in kept], ["T1", "OLD"])
        self.assertEqual(set(skipped), {"H1", "T2", "LOW"})
        self.assertIn("sector full", skipped["T2"])
        self.assertIn("portfolio full", skipped["LOW"])
        self.assertEqual([e["symbol"] for e in ledger.apply_portfolio_limits(new, held.head(0), max_new=2)[0]], ["H1", "T1"])


class Scorecard(SplitCase):
    def test_open_trade_across_split(self):
        self.write_ledger()
        self.split(day="2026-01-07")
        hist = pd.DataFrame([{"symbol": "AAA", "date": d, "close": c} for d, c in (("2026-01-05", 50), ("2026-01-07", 55))])
        with mock.patch("nla.history.load_close_history", return_value=hist), mock.patch("nla.universe.load_active_symbols", return_value=["AAA"]):
            row = scorecard.build_scorecard("2026-01-31").iloc[0]
        self.assertEqual(row.exec_ret_pct, 10)

    def test_closed_trade_uses_exit_price_and_all_months_count(self):
        self.write_ledger(status="stopped", exit_date="2026-01-06", exit_price=92)
        days = ["2026-01-05", "2026-01-06", "2026-02-27"]
        hist = pd.DataFrame([{"symbol": s, "date": d, "close": c} for s, cs in (("AAA", (100, 92, 500)), ("BBB", (10, 11, 20))) for d, c in zip(days, cs)])
        with mock.patch("nla.history.load_close_history", return_value=hist), mock.patch("nla.universe.load_active_symbols", return_value=["BBB"]):
            row = scorecard.build_scorecard("2026-02-28").iloc[0]
        self.assertEqual((row.exec_ret_pct, row.bench_ret_pct, row.closed), (-8, 10, 1))


CSV = "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, TTL_TRD_QNTY, DELIV_PER\n" + "".join(
    f"{s}, {ser}, 24-Dec-2026, 1, 1, 1, 1, 1, 100, 9000000, {d}\n" for s, ser, d in (("AAA", "EQ", 5), ("BBB", "BE", "-"), ("CCC", "GS", 5))
)


class Ingest(unittest.TestCase):
    def test_holiday_copy_is_rejected_without_yahoo_fallback(self):
        with mock.patch.object(ingest.requests, "get", return_value=mock.Mock(text=CSV)), mock.patch.object(ingest, "fetch_yahoo_close") as yahoo, tempfile.TemporaryDirectory() as tmp, mock.patch.object(ingest, "PRICE_DIR", Path(tmp)):
            self.assertEqual(ingest.update_day(date(2026, 12, 25)), "missing")
            yahoo.assert_not_called()
            self.assertEqual(ingest.update_day(date(2026, 12, 24)), "bhavcopy")

    def test_be_is_priced_but_not_in_universe(self):
        with mock.patch.object(ingest.requests, "get", return_value=mock.Mock(text=CSV)):
            df = ingest.fetch_bhavcopy(date(2026, 12, 24))
        self.assertEqual(dict(zip(df.symbol, df.series)), {"AAA": "EQ", "BBB": "BE"})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for d in (22, 23):
                df.drop(columns="series").to_parquet(tmp / f"2026-12-{d}.parquet")
            df.to_parquet(tmp / "2026-12-24.parquet")
            with mock.patch.multiple(universe, PRICE_DIR=tmp, LIQUID_UNIVERSE_CSV=tmp / "u.csv", UNIVERSE_HISTORY_DIR=tmp / "h"):
                self.assertEqual(list(universe.build_liquid_universe().symbol), ["AAA"])


if __name__ == "__main__":
    unittest.main()
