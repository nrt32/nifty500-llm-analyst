"""Ask each free LLM provider one committee-style question. Touches no trades or data files."""

import sys

from nla import llm_client
from nla.entry import _check_scores, _prompt

PROMPT = _prompt("bear", [{"symbol": "TEST", "price_trend": {"ret_63d_pct": 38.0}, "fundamentals": {"pe": 41, "annual_profit_growth_pct": 12}}])


def main() -> int:
    working = 0
    for name, call in (("gemini", llm_client._call_gemini), ("opencode free", llm_client._call_opencode_cli)):
        try:
            answer = _check_scores(call(PROMPT), ["TEST"])[0]
            ok, detail = answer is not None, answer or "answered, but not in the required format"
        except Exception as exc:
            ok, detail = False, llm_client._redact(str(exc))
        working += ok
        print(f"{'WORKS ' if ok else 'FAILED'} {name}: {detail}", flush=True)
    return 0 if working else 1


if __name__ == "__main__":
    sys.exit(main())
