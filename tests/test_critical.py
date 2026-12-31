import io
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

from nla import entry, exits, ingest, ledger, llm_client, models, scorecard, universe

OK = '{"verdict":"%s","conviction":%d,"reason":"r"}'


def side(verdict, conviction=70):
    return {"verdict": verdict, "conviction": conviction, "reason": "r"}


class Committee(unittest.TestCase):
    def test_failed_review_is_never_included(self):
        failed = side(entry.FAILED, 0)
        for bull, bear in ((failed, failed), (side("include"), failed), (failed, side("include"))):
            self.assertEqual(entry.judge(bull, bear)[0], "UNREVIEWED")

    def test_real_verdicts(self):
        self.assertEqual(entry.judge(side("include"), side("include"))[0], "INCLUDED")
        self.assertEqual(entry.judge(side("include"), side("exclude", 50))[0], "INCLUDED")
        self.assertEqual(entry.judge(side("include"), side("exclude", 65))[0], "REJECTED")
        self.assertEqual(entry.judge(side("exclude"), side("include"))[0], "REJECTED")

    def test_unusable_answers_are_failures(self):
        for text in ("sorry", '{"verdict":"maybe","conviction":5}', '{"verdict":"include"}', '{"verdict":["include"],"conviction":5}'):
            with mock.patch.object(llm_client, "_call_gemini", return_value=text), mock.patch.object(
                llm_client, "LLM_PROVIDER", "gemini"
            ), mock.patch.object(llm_client, "_consecutive_failures", 0):
                self.assertEqual(entry._debate_side("{packet}{gate_detail}", {}, "", "bear")["verdict"], entry.FAILED, text)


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
        out = json.dumps({"type": "text", "part": {"text": OK % ("include", 70)}})
        self.assertEqual(llm_client._parse_cli_events(out), (OK % ("include", 70), ""))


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


class Scorecard(LedgerCase):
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
