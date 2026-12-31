"""Ask each free LLM provider one committee-style question. Touches no trades or data files."""

import sys

from nla import llm_client
from nla.entry import BEAR_PROMPT, _parse_verdict

PROMPT = BEAR_PROMPT.format(
    packet='{"symbol": "TEST", "ret_21d_pct": 14.0, "ret_63d_pct": 38.0, "recent_news_headlines": []}',
    gate_detail='{"rsi": 71, "ext_pct": 9.5}',
)


def main() -> int:
    working = 0
    for name, call in (("gemini", llm_client._call_gemini), ("opencode free", llm_client._call_opencode_cli)):
        try:
            verdict = _parse_verdict(call(PROMPT))
            ok, detail = verdict is not None, verdict or "answered, but not in the required format"
        except Exception as exc:
            ok, detail = False, llm_client._redact(str(exc))
        working += ok
        print(f"{'WORKS ' if ok else 'FAILED'} {name}: {detail}", flush=True)
    return 0 if working else 1


if __name__ == "__main__":
    sys.exit(main())
