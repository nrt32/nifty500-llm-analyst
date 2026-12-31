import io
from datetime import date

import pandas as pd
import requests

from nla.config import PRICE_DIR, REFERENCE_DIR, UNIVERSE_CSV, UNIVERSE_MODE, UNIVERSE_SIZE

UNIVERSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"

ETF_URL = "https://archives.nseindia.com/content/equities/eq_etfseclist.csv"
ETF_CSV = REFERENCE_DIR / "nse_etfs.csv"

LIQUID_UNIVERSE_CSV = REFERENCE_DIR / "universe_liquid.csv"
UNIVERSE_HISTORY_DIR = REFERENCE_DIR / "universe_history"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}


def refresh_universe() -> bool:
    try:
        resp = requests.get(UNIVERSE_URL, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or "Symbol" not in df.columns:
            return False
        UNIVERSE_CSV.parent.mkdir(parents=True, exist_ok=True)
        UNIVERSE_CSV.write_text(resp.text, encoding="utf-8")
        return True
    except Exception:
        return False


def refresh_etfs() -> bool:
    """Save NSE's official ETF list. Keeps the previous copy if the download fails or looks wrong."""
    try:
        resp = requests.get(ETF_URL, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.BytesIO(resp.content), encoding="latin-1")
        symbols = sorted(set(df["Symbol"].dropna().astype(str).str.strip()) - {""})
        if len(symbols) < 100:
            raise ValueError(f"only {len(symbols)} ETFs listed")
    except Exception as exc:
        print(f"ETF list not refreshed, using saved copy: {exc}")
        return False
    pd.DataFrame({"symbol": symbols}).to_csv(ETF_CSV, index=False)
    return True


def load_etfs() -> set[str]:
    return set(pd.read_csv(ETF_CSV, keep_default_na=False)["symbol"]) if ETF_CSV.exists() else set()


def load_universe() -> list[str]:
    if not UNIVERSE_CSV.exists():
        raise FileNotFoundError(f"universe file missing: {UNIVERSE_CSV}")
    df = pd.read_csv(UNIVERSE_CSV)
    symbols = df["Symbol"].dropna().astype(str).str.strip().tolist()
    symbols = [s for s in symbols if s]
    if not symbols:
        raise ValueError("universe file has no symbols")
    return symbols


def build_liquid_universe(
    top_n: int = UNIVERSE_SIZE,
    min_price: float = 20.0,
    min_turnover_cr: float = 0.5,
    window_files: int = 20,
    exit_buffer_pct: float = 0.10,
) -> pd.DataFrame:
    paths = sorted(PRICE_DIR.glob("*.parquet"))[-window_files:]
    if not paths:
        raise FileNotFoundError("no daily price parquets found to rank liquidity")
    frames: list[pd.DataFrame] = []
    latest_series: dict[str, str] = {}
    for path in paths:
        try:
            df = pd.read_parquet(path)
        except Exception:
            continue
        if "series" in df.columns:
            latest_series.update(zip(df["symbol"], df["series"].fillna("EQ")))
        if "volume" not in df.columns:
            continue
        df = df[(df["close"] > 0) & (df["volume"] > 0)].copy()
        if df.empty:
            continue
        df["turnover_cr"] = df["close"] * df["volume"] / 1e7
        frames.append(df[["symbol", "close", "turnover_cr"]])
    if not frames:
        raise ValueError("no usable rows in recent price parquets")
    long = pd.concat(frames, ignore_index=True)
    # Latest known series decides: BE/BZ names are priced for held positions but never newly bought.
    long = long[[latest_series.get(s, "EQ") == "EQ" for s in long["symbol"]]]
    long = long[~long["symbol"].isin(load_etfs())]
    latest_close = long.groupby("symbol")["close"].last()
    grouped = long.groupby("symbol")["turnover_cr"].agg(median="median", days="count")
    stats = grouped.join(latest_close.rename("close"))
    stats = stats[
        (stats["days"] >= max(3, len(paths) // 2))
        & (stats["close"] >= min_price)
        & (stats["median"] >= min_turnover_cr)
    ]
    ranked = (
        stats.sort_values("median", ascending=False)
        .reset_index()[["symbol", "close", "median", "days"]]
        .rename(columns={"median": "med_turnover_cr"})
    )
    try:
        existing = set(load_liquid_universe()["symbol"])
    except Exception:
        existing = set()
    exit_rank_cap = int(top_n * (1 + exit_buffer_pct))
    kept_rows: list[pd.DataFrame] = []
    for idx, row in enumerate(ranked.itertuples(index=False), start=1):
        rank_cap = exit_rank_cap if row.symbol in existing else top_n
        if idx <= rank_cap:
            kept_rows.append(pd.DataFrame([{"symbol": row.symbol, "close": row.close, "med_turnover_cr": row.med_turnover_cr, "days": row.days}]))
    ranked_out = pd.concat(kept_rows, ignore_index=True) if kept_rows else ranked.head(0)
    content = ranked_out.to_csv(index=False)
    changed = not LIQUID_UNIVERSE_CSV.exists() or LIQUID_UNIVERSE_CSV.read_text(encoding="utf-8") != content
    LIQUID_UNIVERSE_CSV.parent.mkdir(parents=True, exist_ok=True)
    LIQUID_UNIVERSE_CSV.write_text(content, encoding="utf-8")
    if changed:
        UNIVERSE_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (UNIVERSE_HISTORY_DIR / f"{date.today().isoformat()}.csv").write_text(content, encoding="utf-8")
    return ranked_out


def load_liquid_universe() -> pd.DataFrame:
    if not LIQUID_UNIVERSE_CSV.exists():
        raise FileNotFoundError(f"liquid universe missing: {LIQUID_UNIVERSE_CSV} - run build_liquid_universe first")
    return pd.read_csv(LIQUID_UNIVERSE_CSV)


def load_active_symbols() -> list[str]:
    if UNIVERSE_MODE == "liquid":
        symbols = load_liquid_universe()["symbol"].dropna().astype(str).str.strip().tolist()
        etfs = load_etfs()
        symbols = [s for s in symbols if s and s not in etfs]
        if not symbols:
            raise ValueError("liquid universe has no symbols")
        return symbols
    return load_universe()
