import json
import sys
import traceback
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from nla.config import DATA_DIR, REPORTS_DIR, UNIVERSE_CSV, UNIVERSE_MODE, UNIVERSE_SIZE
from nla.corporate import detect_adjustments
from nla.history import CLOSE_PARQUET, refresh_from_daily
from nla.ingest import day_path, update_day
from nla.exits import run_exit_checks
from nla.ledger import settle_pending_entries
from nla.report import write_report
from nla.universe import LIQUID_UNIVERSE_CSV, build_liquid_universe, refresh_etfs, refresh_universe

IST = timezone(timedelta(hours=5, minutes=30))
PUBLISH_CUTOFF_HOUR = 18
REPAIR_WINDOW_DAYS = 7

SOURCE_LABELS = {
    "exists": "already ingested (idempotent skip)",
    "bhavcopy": "NSE bhavcopy",
    "yahoo": "Yahoo Finance fallback (close only)",
    "missing": "unavailable - likely market holiday",
    "missing-universe": "unavailable - universe file missing",
}


def last_trading_day(now: datetime | None = None) -> date:
    moment = now or datetime.now(IST)
    d = moment.date()
    if d.weekday() < 5 and moment.hour < PUBLISH_CUTOFF_HOUR:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def repair_recent(window: int = REPAIR_WINDOW_DAYS) -> list[str]:
    repaired = []
    today = date.today()
    for offset in range(1, window + 1):
        d = today - timedelta(days=offset)
        if d.weekday() >= 5 or day_path(d).exists():
            continue
        status = update_day(d)
        if status not in {"missing", "missing-universe"}:
            repaired.append(f"{d.isoformat()}={status}")
    return repaired


def render_daily_report(target: date, refreshed: bool, price_source: str, repaired: list[str], history_rows: int | None = None, liquid_n: int | None = None, ledger_settled: int | None = None) -> str:
    lines = [
        f"# Daily Scan {target.isoformat()}",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Date | {target.isoformat()} |",
        f"| Universe list refreshed | {'yes' if refreshed else 'no - cached copy used'} |",
        f"| Price source | {SOURCE_LABELS.get(price_source, price_source)} |",
        f"| Backfilled | {', '.join(repaired) if repaired else 'nothing pending'} |",
    ]
    if liquid_n is not None:
        lines.append(f"| Liquid universe size | {liquid_n} |")
    if ledger_settled is not None:
        lines.append(f"| Ledger tranches settled at next open | {ledger_settled} |")
    if history_rows is not None:
        lines.append(f"| Close history rows | {history_rows} |")
    path = day_path(target)
    if path.exists():
        try:
            df = pd.read_parquet(path)
            lines.append(f"| Rows ingested | {len(df)} |")
            lines.append(f"| Symbols | {df['symbol'].nunique()} |")
        except Exception:
            pass
    lines += ["", "_Not investment advice._"]
    return "\n".join(lines) + "\n"


def _log_error(step: str, exc: Exception) -> str:
    """Full traceback to the run log; short text to status.json, which fails the workflow after data is saved."""
    traceback.print_exception(exc)
    return f"{step} failed: {type(exc).__name__}"


def main() -> int:
    target = last_trading_day()
    refreshed = refresh_universe()
    refresh_etfs()
    if not UNIVERSE_CSV.exists():
        print("universe file unavailable", file=sys.stderr)
        return 2
    if UNIVERSE_MODE == "liquid" and not LIQUID_UNIVERSE_CSV.exists():
        try:
            build_liquid_universe(UNIVERSE_SIZE)
        except Exception:
            pass
    price_source = update_day(target)
    repaired = repair_recent()
    errors: list[str] = []
    adjustments: list[str] = []
    try:
        adjustments = detect_adjustments(last_files=REPAIR_WINDOW_DAYS)
    except Exception as exc:
        errors.append(_log_error("split detection", exc))
    history_rows: int | None = None
    if CLOSE_PARQUET.exists():
        try:
            history_rows = len(refresh_from_daily())
        except Exception as exc:
            errors.append(_log_error("history refresh", exc))
    ledger_settled: int | None = None
    ledger_stopped: int | None = None
    try:
        ledger_settled = settle_pending_entries(target.isoformat())
    except Exception as exc:
        errors.append(_log_error("ledger settlement", exc))
    try:
        ledger_stopped = run_exit_checks(target.isoformat())["exited"]
    except Exception as exc:
        errors.append(_log_error("exit checks", exc))
    liquid_n: int | None = None
    if UNIVERSE_MODE == "liquid":
        try:
            liquid_n = len(build_liquid_universe(UNIVERSE_SIZE))
        except Exception as exc:
            errors.append(_log_error("liquid universe", exc))
    payload = {
        "date": target.isoformat(),
        "universe_refreshed": refreshed,
        "price_source": price_source,
        "repaired": repaired,
        "history_rows": history_rows,
        "liquid_universe": liquid_n,
        "ledger_settled": ledger_settled,
        "ledger_stopped": ledger_stopped,
        "price_adjustments": adjustments,
        "errors": errors,
    }
    (DATA_DIR / "status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_report(
        REPORTS_DIR / "daily" / f"{target.isoformat()}.md",
        render_daily_report(target, refreshed, price_source, repaired, history_rows, liquid_n, ledger_settled),
    )
    print(json.dumps(payload))
    if price_source == "missing-universe":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
