from pathlib import Path

import pandas as pd

from nla import ledger as ledger_store
from nla.config import PRICE_DIR
from nla.corporate import factor_between, load_adjustments

TRAIL_FLOOR_PCT = 0.10
TRAIL_CAP_PCT = 0.20
TREND_BREAK_DAYS = 2
TIME_STOP_SESSIONS = 40


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _trend_breaks(symbols: set[str]) -> dict[str, set[str]]:
    """Sessions on which each symbol completed its second straight close under the 50-day average.

    Uses the full price history, so the average is real from the first day a stock is held.
    """
    from nla.history import load_close_history

    hist = load_close_history()
    hist = hist[hist["symbol"].isin(symbols)].sort_values("date")
    out: dict[str, set[str]] = {}
    for symbol, g in hist.groupby("symbol"):
        below = g["close"] < _ema(g["close"], 50)
        broken = below.rolling(TREND_BREAK_DAYS).sum() == TREND_BREAK_DAYS
        broken.iloc[:50] = False  # too little history for a 50-day average
        out[symbol] = set(g.loc[broken, "date"].astype(str))
    return out


def _exit_for_session(row: pd.Series, bar: pd.Series, closes: pd.Series, trend_broken: bool = False) -> tuple[str, str, float] | None:
    """Return (kind, reason, price) if the position exits this session.

    `closes` holds the symbol's closes from the entry session up to and including this one.
    """
    exec_price = float(row["exec_price"])
    stop_pct = _num(row.get("stop_pct"))
    close = _num(bar.get("close"))
    open_ = _num(bar.get("open"))
    low = _num(bar.get("low"))
    if low is None:
        low = close  # close-only fallback file
    if stop_pct is not None and low is not None:
        level = round(exec_price * (1 - stop_pct), 2)
        if low <= level:
            # A gap through the stop fills at the open, not at the (better) stop level.
            gap_price = open_ if open_ is not None and open_ > 0 else (close if _num(bar.get("low")) is None else level)
            return "initial_stop", f"initial stop {stop_pct * 100:.1f}%", min(level, gap_price)
    if close is None or closes.empty:
        return None
    high_water = float(closes.max())
    if len(closes) >= 15:
        vol = float(closes.pct_change().dropna().tail(14).abs().mean())
        trail_pct = min(max(2 * vol, TRAIL_FLOOR_PCT), TRAIL_CAP_PCT)
        if close < round(high_water * (1 - trail_pct), 2) and high_water > exec_price:
            return "trailing_stop", f"trailing {trail_pct * 100:.0f}% off high {high_water:.2f}", close
    sessions_held = len(closes) - 1
    if trend_broken and sessions_held >= TREND_BREAK_DAYS:
        return "trend_break", f"trend break: {TREND_BREAK_DAYS} closes under EMA50", close
    if sessions_held >= TIME_STOP_SESSIONS and close < exec_price:
        return "time_stop", f"time stop after {sessions_held} sessions", close
    return None


def run_exit_checks(target_date: str, price_dir=None) -> dict[str, int]:
    """Check every open position against every session since entry, oldest first.

    Replaying from entry means a failed or skipped daily run never loses a stop:
    the exit is recorded on the day, and at the price, it really happened.
    Prices after a split are restated in entry-day share terms, so exit_price compares directly with exec_price.
    """
    price_dir = Path(price_dir) if price_dir else Path(PRICE_DIR)
    counts = {"initial_stop": 0, "trailing_stop": 0, "trend_break": 0, "time_stop": 0}
    ledger = ledger_store.load_ledger()
    open_rows = ledger[
        (ledger["status"] == "open") & ledger["exec_price"].notna() & (ledger["exec_date"].astype(str) <= target_date)
    ]
    if open_rows.empty:
        return {"exited": 0, **counts}
    first = open_rows["exec_date"].astype(str).min()
    symbols = set(open_rows["symbol"].astype(str))
    frames = []
    for path in sorted(price_dir.glob("????-??-??.parquet")):
        if first <= path.stem <= target_date:
            day = pd.read_parquet(path)
            day = day[day["symbol"].isin(symbols)].copy()
            day["session"] = path.stem
            frames.append(day)
    if not frames:
        return {"exited": 0, **counts}
    bars_by_symbol = {s: g.sort_values("session") for s, g in pd.concat(frames, ignore_index=True).groupby("symbol")}
    adjustments = load_adjustments()
    trend_breaks = _trend_breaks(symbols)
    for idx, row in open_rows.iterrows():
        bars = bars_by_symbol.get(str(row["symbol"]))
        if bars is None:
            continue
        bars = bars[bars["session"] >= str(row["exec_date"])].reset_index(drop=True)
        factors = [factor_between(str(row["symbol"]), str(row["exec_date"]), s, adjustments) for s in bars["session"]]
        for column in ("open", "low", "close"):
            if column in bars.columns:
                bars[column] = bars[column].astype(float) / factors
        for i, bar in bars.iterrows():
            hit = _exit_for_session(row, bar, bars["close"].iloc[: i + 1].dropna(), bar["session"] in trend_breaks.get(str(row["symbol"]), set()))
            if hit:
                kind, reason, price = hit
                ledger.loc[idx, "status"] = "stopped" if "stop" in reason else "exited"
                ledger.loc[idx, "exit_date"] = bar["session"]
                ledger.loc[idx, "exit_price"] = round(price, 2)
                ledger.loc[idx, "exit_reason"] = reason
                counts[kind] += 1
                break
    if any(counts.values()):
        ledger.to_csv(ledger_store.LEDGER_CSV, index=False)
    return {"exited": sum(counts.values()), **counts}
