"""Everything the Bull and Bear agents are shown about one stock."""

import re
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

import feedparser
import pandas as pd

from nla.config import PRICE_DIR, UNIVERSE_CSV
from nla.fundamentals import fetch_fundamentals
from nla.sector import _canonical
from nla.tickertape import enrich_symbol

NEWS_URL = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
NEWS_DAYS = 30
NEWS_LIMIT = 8
FUNDAMENTALS_TTL_DAYS = 7
UNKNOWN_SECTOR = ("", "-", "nan", "Unclassified")
MARKET_INDEX = "^CRSLDX"  # Nifty 500

SCREENER_FIELDS = {"roce": "roce_pct", "roe": "roe_pct", "stock p/e": "pe", "dividend yield": "dividend_yield_pct", "market cap": "market_cap_cr"}
TICKERTAPE_FIELDS = {
    "tt_indpe": "industry_pe",
    "tt_pb": "price_to_book",
    "tt_indpb": "industry_price_to_book",
    "tt_beta": "beta",
    "tt_revenue_growth_pct": "annual_revenue_growth_pct",
    "tt_profit_growth_pct": "annual_profit_growth_pct",
    "tt_income_period": "latest_annual_period",
    "tt_growth_tag": "growth_vs_peers",
    "tt_profitability_tag": "profitability_vs_peers",
    "tt_valuation_tag": "valuation_vs_peers",
}


# Reported as missing when absent, because they decide most fundamental arguments.
KEY_FUNDAMENTALS = ("roce_pct", "pe", "debt_to_equity", "latest_quarter_revenue_growth_yoy_pct", "latest_quarter_profit_growth_yoy_pct")


def _pct(value) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value) * 100, 1)


def refresh_fundamentals(symbol: str) -> dict:
    """Fresh Screener and Tickertape data. Either source may fail; whatever was fetched is returned."""
    payload: dict = {}
    for fetch in (fetch_fundamentals, enrich_symbol):
        try:
            payload = fetch(symbol, ttl_days=FUNDAMENTALS_TTL_DAYS)
        except Exception as exc:
            print(f"inputs {symbol}: {fetch.__name__} failed: {exc}", file=sys.stderr)
        time.sleep(1)
    return payload


def yahoo_profile(symbol: str) -> dict:
    """Name, sector, debt, latest-quarter growth, price-to-book and beta. Covers stocks Tickertape does not list."""
    import yfinance as yf

    try:
        return yf.Ticker(f"{symbol}.NS").get_info() or {}
    except Exception as exc:
        print(f"inputs {symbol}: yahoo profile failed: {exc}", file=sys.stderr)
        return {}


def summarise_yahoo(info: dict) -> dict:
    out = {}
    if isinstance(info.get("debtToEquity"), (int, float)):
        out["debt_to_equity"] = round(info["debtToEquity"] / 100, 2)  # Yahoo gives a percentage
    for key, label in (("revenueGrowth", "latest_quarter_revenue_growth_yoy_pct"), ("earningsGrowth", "latest_quarter_profit_growth_yoy_pct")):
        if isinstance(info.get(key), (int, float)):
            out[label] = _pct(info[key])
    # Tickertape has these too, but it refuses requests from GitHub's servers.
    for key, label in (("priceToBook", "price_to_book"), ("beta", "beta")):
        if isinstance(info.get(key), (int, float)):
            out[label] = round(info[key], 2)
    return out


def summarise_fundamentals(payload: dict) -> dict:
    out = {}
    for source, fields in ((payload.get("metrics") or {}, SCREENER_FIELDS), (payload.get("tickertape") or {}, TICKERTAPE_FIELDS)):
        for key, label in fields.items():
            value = source.get(key)
            if value not in (None, ""):
                out[label] = round(value, 2) if isinstance(value, float) else value
    return out


def market_trend() -> dict | None:
    import yfinance as yf

    try:
        close = yf.Ticker(MARKET_INDEX).history(period="1y")["Close"].dropna()
        if len(close) < 64:
            raise ValueError(f"only {len(close)} sessions")
    except Exception as exc:
        print(f"inputs: market trend unavailable: {exc}", file=sys.stderr)
        return None
    last = float(close.iloc[-1])
    out = {"index": "Nifty 500", "ret_21d_pct": _pct(last / close.iloc[-22] - 1), "ret_63d_pct": _pct(last / close.iloc[-64] - 1), "above_50d_average": bool(last > close.tail(50).mean())}
    if len(close) >= 200:
        out["above_200d_average"] = bool(last > close.tail(200).mean())
    return out


def trading_activity(symbols: list[str]) -> dict[str, dict]:
    """Typical traded value, and whether delivery (real buying, not intraday) is rising."""
    frames = []
    for path in sorted(PRICE_DIR.glob("????-??-??.parquet"))[-20:]:
        day = pd.read_parquet(path)
        if {"volume", "delivery_pct"}.issubset(day.columns):
            frames.append(day.loc[day["symbol"].isin(symbols), ["symbol", "close", "volume", "delivery_pct"]].assign(session=path.stem))
    if not frames:
        return {}
    out = {}
    for symbol, g in pd.concat(frames, ignore_index=True).sort_values("session").groupby("symbol"):
        delivery = g["delivery_pct"].dropna()
        out[symbol] = {"median_daily_traded_value_cr": round(float((g["close"] * g["volume"]).median() / 1e7), 1)}
        if len(delivery) >= 10:
            out[symbol]["delivery_pct_last_5_sessions"] = round(float(delivery.tail(5).mean()), 1)
            out[symbol]["delivery_pct_last_20_sessions"] = round(float(delivery.mean()), 1)
    return out


def company_names() -> dict[str, str]:
    try:
        df = pd.read_csv(UNIVERSE_CSV)
        return dict(zip(df["Symbol"].astype(str), df["Company Name"].astype(str)))
    except (OSError, KeyError, ValueError):
        return {}


def recent_news(symbol: str, name: str | None) -> list[dict]:
    """Dated headlines from the last 30 days, newest first."""
    short = re.sub(r"\s+(Ltd|Limited)\.?$", "", name.strip(), flags=re.I) if name else symbol
    feed = feedparser.parse(NEWS_URL.format(query=quote_plus(f'"{short}" share when:{NEWS_DAYS}d')))
    if feed.get("bozo") and not feed.entries:
        raise ValueError(f"news feed failed: {feed.get('bozo_exception')}")
    oldest = datetime.now(timezone.utc) - timedelta(days=NEWS_DAYS)
    items = []
    for e in feed.entries:
        if not e.get("published_parsed"):
            continue
        when = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
        if when >= oldest:
            items.append((when, e.title))
    return [{"date": w.date().isoformat(), "headline": t[:200]} for w, t in sorted(items, reverse=True)[:NEWS_LIMIT]]


def sector_strength(sector: str, rs: pd.DataFrame | None) -> dict | None:
    if rs is None or rs.empty or sector not in set(rs["sector"]):
        return None
    row = rs[rs["sector"] == sector].iloc[0]
    return {
        "rank": f"{int(row['rs_rank'])} of {len(rs)} (1 = strongest)",
        "excess_vs_market_21d_pct": _pct(row.get("excess_21d")),
        "excess_vs_market_63d_pct": _pct(row.get("excess_63d")),
    }


def build_packet(cand: dict, sector: str, rs: pd.DataFrame | None, market: dict | None, activity: dict | None, names: dict[str, str]) -> tuple[dict, str]:
    """Return (packet, sector). Anything unavailable is named in `missing_data`, never silently dropped."""
    symbol = str(cand["symbol"])
    payload = refresh_fundamentals(symbol)
    tickertape = payload.get("tickertape") or {}
    yahoo = yahoo_profile(symbol)
    industry = yahoo.get("industry") or tickertape.get("tt_gics_industry")
    if sector in UNKNOWN_SECTOR:
        sector = yahoo.get("sector") or _canonical(tickertape.get("tt_gics_sector") or "-")
    name = names.get(symbol) or yahoo.get("longName") or tickertape.get("name")
    try:
        news = recent_news(symbol, name)
    except Exception as exc:
        print(f"inputs {symbol}: {exc}", file=sys.stderr)
        news = None
    gate = cand["_gate"]["detail"]
    fundamentals = {**summarise_fundamentals(payload), **summarise_yahoo(yahoo)}
    packet = {
        "symbol": symbol,
        "company": name,
        "sector": None if sector in UNKNOWN_SECTOR else sector,
        "industry": industry or None,
        "price_trend": {
            "price": round(float(cand["price"]), 2),
            "ret_21d_pct": _pct(cand.get("ret_21d")),
            "ret_63d_pct": _pct(cand.get("ret_63d")),
            "ret_126d_pct": _pct(cand.get("ret_126d")),
        },
        "entry_signal": {
            "type": gate["style"],
            "rsi14": gate["rsi"],
            "pct_above_21d_average": gate["ext_pct"],
            "volume_vs_normal": gate["vol_ratio"],
            "pct_from_52w_high": gate["dist_52w_high"],
        },
        "trading_activity": activity,
        "sector_strength": sector_strength(sector, rs),
        "market_trend": market,
        "fundamentals": fundamentals or None,
        "news_last_30_days": news,
    }
    missing = [k for k, v in packet.items() if v is None]
    if fundamentals:
        missing += [f"fundamentals.{label}" for label in KEY_FUNDAMENTALS if label not in fundamentals]
    packet = {k: v for k, v in packet.items() if v is not None}
    packet["missing_data"] = missing
    return packet, sector
