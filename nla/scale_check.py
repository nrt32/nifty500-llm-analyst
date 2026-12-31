"""Score the current candidates twice to see whether the 0-100 scale is stable and useful. Logs no trades."""

import sys
from statistics import mean

from nla import entry
from nla.factors import momentum_ranks
from nla.history import load_close_history
from nla.sector import load_sector_map, relative_strength
from nla.universe import load_active_symbols

STOCKS = 10
MAX_SWING = 8  # average change in a stock's combined score between two identical runs
MIN_SPREAD = 15  # gap between the best and worst stock


def main() -> int:
    hist = load_close_history()
    hist = hist[hist["symbol"].isin(set(load_active_symbols()))]
    smap = load_sector_map()
    candidates, _ = entry.find_candidates(momentum_ranks(hist), hist, limit=STOCKS)
    packets = [p for p, _ in entry.build_packets(candidates, smap, relative_strength(hist, smap))]
    print(f"{len(packets)} candidates; missing data: " + "; ".join(f"{p['symbol']}: {', '.join(p['missing_data']) or 'none'}" for p in packets))
    first = entry.score_all(packets)
    model = next((s[k]["model"] for s in first for k in ("bull", "bear") if s[k]["model"]), None)
    if model is None:
        print("FAILED: no model answered")
        return 1
    second = entry._score_packets(packets, model, strict=True)
    print(f"model: {model[1]}\n{'symbol':<12} bull  bear  combined (run 1 / run 2)")
    pairs = []
    for packet, a, b in zip(packets, first, second):
        ca, cb = entry.decide(a["bull"], a["bear"])[1], entry.decide(b["bull"], b["bear"])[1]
        print(f"{packet['symbol']:<12} {a['bull']['score']}/{b['bull']['score']}  {a['bear']['score']}/{b['bear']['score']}  {ca} / {cb}")
        print(f"    bull: {a['bull']['reason']}\n    bear: {a['bear']['reason']}")
        if ca is not None and cb is not None:
            pairs.append((packet["symbol"], ca, cb))
    if len(pairs) < 3:
        print(f"FAILED: only {len(pairs)} stocks were scored twice")
        return 1
    swing = mean(abs(a - b) for _, a, b in pairs)
    averages = [(a + b) / 2 for _, a, b in pairs]
    spread = max(averages) - min(averages)
    tops = [{s for s, *_ in sorted(pairs, key=lambda p: -p[run])[: entry.MAX_NEW_PER_WEEK]} for run in (1, 2)]
    above = sum(a > entry.NO_EDGE for a in averages)
    print(f"\naverage swing between runs: {swing:.1f} (want <= {MAX_SWING})")
    print(f"spread best to worst: {spread:.1f} (want >= {MIN_SPREAD})")
    print(f"above {entry.NO_EDGE}: {above} of {len(pairs)}")
    print(f"top {entry.MAX_NEW_PER_WEEK}: run 1 {sorted(tops[0])}, run 2 {sorted(tops[1])}")
    ok = swing <= MAX_SWING and spread >= MIN_SPREAD
    print("PASS" if ok else "NOT GOOD ENOUGH: adjust the prompt before relying on these scores")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
