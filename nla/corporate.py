"""Splits, bonuses and demergers.

Raw prices stay untouched on disk. Each event is one row in price_adjustments.csv and is applied on read:
prices before `ex_date` are multiplied by `factor` (0.5 for a 2-for-1 split). Edit that file to correct an
event; set factor to 1 to ignore one.
"""

import argparse
import sys
from datetime import date, timedelta
from fractions import Fraction

import pandas as pd

from nla.config import PRICE_DIR, REFERENCE_DIR

ADJUSTMENTS_CSV = REFERENCE_DIR / "price_adjustments.csv"
COLUMNS = ["symbol", "ex_date", "factor", "source"]

# NSE circuit limits stop most stocks moving over 20% in a day, so an opening gap this large is a corporate action.
CERTAIN_GAP = 0.70
# Smaller gaps (e.g. a 1-for-4 bonus) can also be a real crash: these need Yahoo to list a split.
POSSIBLE_GAP = 0.87
SNAP_TOLERANCE = 0.05
RATIOS = sorted({Fraction(a, b) for b in range(2, 11) for a in range(1, b) if a == 1 or b - a == 1} | {Fraction(2, 5), Fraction(3, 5), Fraction(1, 15), Fraction(1, 20), Fraction(1, 50), Fraction(1, 100)})


def load_adjustments() -> pd.DataFrame:
    if not ADJUSTMENTS_CSV.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(ADJUSTMENTS_CSV, dtype={"symbol": str, "ex_date": str}, keep_default_na=False)


def factor_between(symbol: str, after: str, upto: str, adjustments: pd.DataFrame) -> float:
    """Combined factor of events with after < ex_date <= upto."""
    hits = adjustments[(adjustments["symbol"] == symbol) & (adjustments["ex_date"] > after) & (adjustments["ex_date"] <= upto)]
    return float(hits["factor"].astype(float).prod())


def adjust_history(hist: pd.DataFrame) -> pd.DataFrame:
    """Restate closes in today's share terms. An event already reflected in the data is skipped."""
    events = load_adjustments()
    events = events[events["symbol"].isin(set(hist["symbol"]))]
    if events.empty:
        return hist
    out = hist.copy()
    out["close"] = out["close"].astype(float)
    days = out["date"].astype(str)
    for symbol, group in events.groupby("symbol"):
        rows = out.index[out["symbol"] == symbol]
        order = days[rows].sort_values()
        for event in group.itertuples():
            before, after = order[order < event.ex_date], order[order >= event.ex_date]
            if before.empty or after.empty:
                continue
            factor = float(event.factor)
            step = out.at[after.index[0], "close"] / out.at[before.index[-1], "close"]
            # Yahoo closes arrive already adjusted: only correct when the jump is really there.
            if abs(step - factor) < abs(step - 1):
                out.loc[before.index, "close"] *= factor
    return out


def adjust_volume(day: pd.DataFrame, session: str) -> pd.DataFrame:
    """Restate one session's volume in today's share terms, so a split does not look like a volume spike."""
    events = load_adjustments()
    later = events[events["ex_date"] > session]
    if later.empty or "volume" not in day.columns:
        return day
    factors = later.assign(factor=later["factor"].astype(float)).groupby("symbol")["factor"].prod()
    return day.assign(volume=day["volume"] / day["symbol"].map(factors).fillna(1.0))


def _snap(ratio: float) -> float:
    best = min(RATIOS, key=lambda r: abs(ratio / float(r) - 1))
    return round(float(best), 6) if abs(ratio / float(best) - 1) <= SNAP_TOLERANCE else round(ratio, 4)


def _yahoo_lists_split(symbol: str, day: str) -> bool:
    import yfinance as yf

    try:
        splits = yf.Ticker(f"{symbol}.NS").splits
    except Exception as exc:
        print(f"could not check {symbol} split on Yahoo: {exc}", file=sys.stderr)
        return False
    target = date.fromisoformat(day)
    return any(abs(ts.date() - target) <= timedelta(days=3) for ts in splits.index)


def detect_adjustments(last_files: int | None = None) -> list[str]:
    """Record new events found in recent price files (all files when last_files is None)."""
    known = load_adjustments()
    seen = set(zip(known["symbol"], known["ex_date"]))
    rows = []
    paths = sorted(PRICE_DIR.glob("????-??-??.parquet"))
    for path in paths[-last_files:] if last_files else paths:
        day = pd.read_parquet(path)
        if not {"open", "prev_close"}.issubset(day.columns):
            continue
        day = day[(day["open"] > 0) & (day["prev_close"] > 0)]
        ratios = day["open"] / day["prev_close"]
        for symbol, ratio in zip(day.loc[ratios < POSSIBLE_GAP, "symbol"], ratios[ratios < POSSIBLE_GAP]):
            if (symbol, path.stem) in seen:
                continue
            if ratio <= CERTAIN_GAP:
                source = "opening gap"
            elif _yahoo_lists_split(symbol, path.stem):
                source = "opening gap + yahoo"
            else:
                continue
            rows.append({"symbol": symbol, "ex_date": path.stem, "factor": _snap(float(ratio)), "source": source})
    if rows:
        new = pd.DataFrame(rows, columns=COLUMNS)
        merged = pd.concat([known, new], ignore_index=True) if len(known) else new
        merged.sort_values(["ex_date", "symbol"]).to_csv(ADJUSTMENTS_CSV, index=False)
    return [f"{r['symbol']} {r['ex_date']} x{r['factor']}" for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corporate")
    parser.add_argument("--last-files", type=int, help="only scan the newest N price files")
    args = parser.parse_args(argv)
    print("\n".join(detect_adjustments(args.last_files)) or "no new events")
    return 0


if __name__ == "__main__":
    sys.exit(main())
