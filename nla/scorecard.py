import argparse
import calendar
import math
import sys
from datetime import date, timedelta

import pandas as pd

from nla.config import REPORTS_DIR
from nla.ledger import load_ledger
from nla.report import write_report


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def build_scorecard(as_of: str) -> pd.DataFrame:
    """One row per weekly tranche, for every trade entered up to `as_of` (YYYY-MM-DD).

    Closed trades are scored at their recorded exit price; the benchmark covers the same days for each trade.
    """
    from nla.corporate import factor_between, load_adjustments
    from nla.history import load_close_history
    from nla.universe import load_active_symbols

    ledger = load_ledger()
    ledger = ledger[ledger["entry_date"].astype(str) <= as_of]
    if ledger.empty:
        return pd.DataFrame()
    hist = load_close_history()
    active = set(load_active_symbols())
    # Held names may have left the universe (e.g. moved to BE), so keep them priced.
    hist = hist[hist["symbol"].isin(active | set(ledger["symbol"]))]
    closes = hist.assign(date=hist["date"].astype(str)).pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    closes = closes[closes.index <= as_of]
    latest = str(closes.index.max())
    bench = closes[[c for c in closes.columns if c in active]]

    def bench_return(start: str, end: str) -> float | None:
        if start not in bench.index or end not in bench.index:
            return None
        return float((bench.loc[end] / bench.loc[start] - 1).mean()) * 100

    adjustments = load_adjustments()
    newest = str(hist["date"].max())
    rows = []
    for week, tranche in ledger.groupby("week"):
        signal, executed, benchmark, sessions = [], [], [], []
        closed = 0
        for _, r in tranche.iterrows():
            if pd.isna(r["exec_price"]):
                continue
            exec_day = str(r["exec_date"])
            is_closed = r["status"] != "open" and str(r["exit_date"]) <= as_of
            end = str(r["exit_date"]) if is_closed else latest
            series = closes[r["symbol"]].dropna() if r["symbol"] in closes.columns else pd.Series(dtype=float)
            if is_closed:
                closed += 1
                price = float(r["exit_price"])
            elif end > exec_day and not series.empty:
                # History is in today's share terms; the ledger is in entry-day terms.
                price = float(series.iloc[-1]) / factor_between(r["symbol"], exec_day, newest, adjustments)
            else:
                continue
            signal_price = float(r["signal_price"]) * factor_between(r["symbol"], str(r["entry_date"]), exec_day, adjustments)
            signal.append((price / signal_price - 1) * 100)
            executed.append((price / float(r["exec_price"]) - 1) * 100)
            sessions.append(int(((closes.index > exec_day) & (closes.index <= end)).sum()))
            b = bench_return(exec_day, end)
            if b is not None:
                benchmark.append(b)
        rows.append(
            {
                "week": week,
                "names": len(tranche),
                "signal_ret_pct": _mean(signal),
                "exec_ret_pct": _mean(executed),
                "bench_ret_pct": _mean(benchmark),
                "closed": closed,
                "sessions_held": round(sum(sessions) / len(sessions)) if sessions else 0,
                "as_of": latest,
            }
        )
    return pd.DataFrame(rows)


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:+.2f}%"


def render(df: pd.DataFrame, month: str) -> str:
    any_accruing = bool((df["sessions_held"] == 0).any()) if not df.empty else False
    lines = [
        f"# Paper Scorecard {month}",
        "",
        f"Generated {date.today().isoformat()}.",
        "",
        "## What this is",
        "",
        "This is the **validation scoreboard** for the paper ledger. Every week the system records the names the entry committee *would have bought* (`data/ledger/paper_ledger.csv`). This report grades **all trades to date**, open and closed, against an equal-weight benchmark of the whole universe over the same days.",
        "",
        "It answers one question: *does the signal actually beat just holding the market?* A consistent positive edge across months is what earns this system real capital; without it, weights get tuned or factors rethought (Phase 5).",
        "",
        "## How to read each column",
        "",
        "- **Signal Ret** - mean return per name from the decision-day close to the exit, or to now if still open. Measures raw signal quality.",
        "- **Exec Ret** - mean return per name from the NEXT session's open to the exit, or to now if still open. What a human acting on the Sunday report could realistically achieve. The gap vs Signal is execution cost.",
        "- **Benchmark** - equal-weight return of all universe names over the identical window. Edge = Exec Ret minus Benchmark.",
        "- **Closed** - names already exited by any exit rule.",
        "- **Sessions Held** - average per trade.",
        "",
        "## Tranches",
        "",
        "| Week | Names | Sessions Held | Signal Ret | Exec Ret | Benchmark | Edge (Exec-Bench) | Closed | As of |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    edges: list[float] = []
    for _, r in df.iterrows():
        edge = (
            round(r["exec_ret_pct"] - r["bench_ret_pct"], 2)
            if pd.notna(r["exec_ret_pct"]) and pd.notna(r["bench_ret_pct"])
            else None
        )
        if edge is not None:
            edges.append(edge)
        lines.append(
            f"| {r['week']} | {r['names']} | {r['sessions_held']} | {_fmt(r['signal_ret_pct'])} | {_fmt(r['exec_ret_pct'])} "
            f"| {_fmt(r['bench_ret_pct'])} | {_fmt(edge)} | {r['closed']} | {r['as_of']} |"
        )
    lines += ["", "### Reading today's numbers", ""]
    if any_accruing:
        lines.append(
            "- Tranches showing `-` were logged at the most recent close, so no trading session has elapsed since entry; returns start accruing from the next session."
        )
    if not edges:
        lines.append("- No measurable edge yet. Meaningful readout begins after ~4+ weeks of accrued sessions; the real verdict needs the full 3-6 month shadow window.")
    elif len(edges) < 4:
        mean_edge = round(sum(edges) / len(edges), 2)
        lines.append(
            f"- Early mean edge: {mean_edge:+.2f}% per tranche - far too few tranches to trust; treat as a curiosity until ~4+ accrue."
        )
    else:
        mean_edge = round(sum(edges) / len(edges), 2)
        verdict = "beating" if mean_edge > 0 else "trailing"
        lines.append(f"- Mean edge across {len(edges)} tranches: {mean_edge:+.2f}% - currently {verdict} the benchmark.")
    lines += [
        "",
        "---",
        "_Not investment advice. Paper returns exclude brokerage/slippage/taxes; small samples are noise._",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scorecard")
    # The job runs on the 1st, so the month to report on is the one that just ended.
    last_month = date.today().replace(day=1) - timedelta(days=1)
    parser.add_argument("--month", default=last_month.strftime("%Y-%m"), help="YYYY-MM; scores all trades up to its end")
    args = parser.parse_args(argv)
    year, month = map(int, args.month.split("-"))
    as_of = date(year, month, calendar.monthrange(year, month)[1]).isoformat()
    df = build_scorecard(as_of)
    if df.empty:
        print(f"no ledger entries up to {as_of}")
        return 0
    path = write_report(REPORTS_DIR / "scorecard" / f"{args.month}.md", render(df, args.month))
    print(f"scorecard written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
