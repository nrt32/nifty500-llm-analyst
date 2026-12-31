import contextlib
import io
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from nla.config import PRICE_DIR
from nla.universe import HEADERS, load_active_symbols

BHAVCOPY_URL = "https://archives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"

PRICE_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "delivery_pct",
    "series",
]

# BE/BZ = trade-for-trade. Kept so a held stock that is moved there stays priced and stoppable;
# the liquid universe still only admits EQ (see universe.py).
KEEP_SERIES = ("EQ", "BE", "BZ")

RENAME_MAP = {
    "OPEN_PRICE": "open",
    "HIGH_PRICE": "high",
    "LOW_PRICE": "low",
    "CLOSE_PRICE": "close",
    "PREV_CLOSE": "prev_close",
    "TTL_TRD_QNTY": "volume",
    "DELIV_PER": "delivery_pct",
}

NUMERIC_COLUMNS = ["open", "high", "low", "close", "prev_close", "volume", "delivery_pct"]


class NotATradingDay(Exception):
    """NSE served another day's file: a holiday, or the day is not published yet."""


def day_path(d: date) -> Path:
    return PRICE_DIR / f"{d.isoformat()}.parquet"


def fetch_bhavcopy(d: date) -> pd.DataFrame | None:
    url = BHAVCOPY_URL.format(ddmmyyyy=d.strftime("%d%m%Y"))
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        raw = pd.read_csv(io.StringIO(resp.text))
    except Exception:
        return None
    raw.columns = [str(c).strip() for c in raw.columns]
    needed = {"SYMBOL", "SERIES", "DATE1"} | set(RENAME_MAP)
    if not needed.issubset(raw.columns) or raw.empty:
        return None
    file_dates = set(pd.to_datetime(raw["DATE1"].astype(str).str.strip(), format="%d-%b-%Y").dt.date)
    if file_dates != {d}:
        raise NotATradingDay(f"asked for {d}, file contains {sorted(file_dates)}")
    raw = raw.rename(columns=RENAME_MAP)
    raw["SYMBOL"] = raw["SYMBOL"].astype(str).str.strip()
    raw["SERIES"] = raw["SERIES"].astype(str).str.strip()
    raw = raw[raw["SERIES"].isin(KEEP_SERIES)]
    if raw.empty:
        return None
    raw = raw.sort_values("SERIES", key=lambda s: s.map(KEEP_SERIES.index), kind="stable").drop_duplicates("SYMBOL")
    out = raw[["SYMBOL", "SERIES"] + NUMERIC_COLUMNS].rename(columns={"SYMBOL": "symbol", "SERIES": "series"}).copy()
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col].astype(str).str.strip(), errors="coerce")
    out = out.dropna(subset=["close"])
    if out.empty:
        return None
    out.insert(1, "date", d)
    return out[PRICE_COLUMNS].reset_index(drop=True)


def fetch_yahoo_close(symbols: list[str], start: date, end: date) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["symbol", "date", "close"])
    logging.getLogger("yfinance").disabled = True
    tickers = [f"{s}.NS" for s in symbols]
    frames: list[pd.DataFrame] = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        noise = io.StringIO()
        try:
            with contextlib.redirect_stdout(noise), contextlib.redirect_stderr(noise):
                data = yf.download(
                    tickers=chunk,
                    start=start.isoformat(),
                    end=(end + timedelta(days=1)).isoformat(),
                    interval="1d",
                    progress=False,
                    threads=False,
                    auto_adjust=False,
                )
        except Exception:
            continue
        if data is None or data.empty or "Close" not in data.columns:
            continue
        close = data["Close"].copy()
        if isinstance(close, pd.Series):
            close = close.to_frame(name=chunk[0])
        idx_name = close.index.name or "date"
        long = close.reset_index().melt(id_vars=idx_name, var_name="ticker", value_name="close")
        long = long.dropna(subset=["close"]).rename(columns={idx_name: "date"})
        if long.empty:
            continue
        frames.append(long)
    if not frames:
        return empty
    combined = pd.concat(frames, ignore_index=True)
    combined["symbol"] = combined["ticker"].astype(str).str.removesuffix(".NS")
    combined["date"] = pd.to_datetime(combined["date"]).dt.date
    return combined[["symbol", "date", "close"]]


def update_day(d: date) -> str:
    path = day_path(d)
    if path.exists():
        return "exists"
    try:
        bhavcopy = fetch_bhavcopy(d)
    except NotATradingDay as exc:
        print(f"skipping {d}: {exc}")
        return "missing"
    if bhavcopy is not None and not bhavcopy.empty:
        bhavcopy.to_parquet(path, index=False)
        return "bhavcopy"
    try:
        symbols = load_active_symbols()
    except Exception:
        return "missing-universe"
    yahoo = fetch_yahoo_close(symbols, d, d)
    if yahoo.empty:
        return "missing"
    yahoo.to_parquet(path, index=False)
    return "yahoo"
