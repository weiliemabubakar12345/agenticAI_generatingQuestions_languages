"""
Smallest possible call to one model, to see WHY a model fails inside the sweep.

    python tools/probe_model.py qwen3:4b
    python tools/probe_model.py qwen3:4b --no-json-mode --timeout 300

Sends a one-line request with a hard timeout and NO client-side retries, then prints
how long it took, why generation stopped, token counts and whether the reply carried
a separate reasoning field. It never edits files.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from openai import OpenAI  # noqa: E402
from core.config import OLLAMA_BASE_URL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=None)
    args = ap.parse_args()

    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=args.timeout, max_retries=0)
    kw = {} if args.no_json_mode else {"response_format": {"type": "json_object"}}
    if args.max_tokens:
        kw["max_tokens"] = args.max_tokens
    print(f"server: {OLLAMA_BASE_URL}\nmodel : {args.model}   json_mode={not args.no_json_mode}   timeout={args.timeout}s")
    t0 = time.perf_counter()
    try:
        r = client.chat.completions.create(
            model=args.model, **kw,
            messages=[{"role": "user", "content": 'Reply with exactly this JSON and nothing else: {"verdict": "accept"}'}])
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED after {time.perf_counter() - t0:.1f}s: {type(exc).__name__}: {exc}")
        return
    d = r.model_dump()
    msg = d["choices"][0]["message"]
    print(f"OK after {time.perf_counter() - t0:.1f}s")
    print("finish_reason:", d["choices"][0].get("finish_reason"))
    print("usage        :", d.get("usage"))
    print("message keys :", sorted(k for k, v in msg.items() if v))
    print("content      :", repr((msg.get("content") or "")[:300]))
    for k in ("reasoning", "reasoning_content", "thinking"):
        if msg.get(k):
            print(f"{k:13}: {len(msg[k])} chars, starts: {msg[k][:200]!r}")


if __name__ == "__main__":
    main()
