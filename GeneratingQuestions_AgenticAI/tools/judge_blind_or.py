# damida - 2026-11-30 - new: second key-blind judge from another vendor (paper_r5/PLAN_round5.md addendum 2026-11-30, point 2).
# Same prompt, same level specifications, same JSON schema and the same validity rule as tools/judge_blind.py; only the model and the
# API differ (OpenRouter chat completions with a strict json_schema response format instead of the Anthropic SDK).
"""
    ../.venv_lex/bin/python -B tools/judge_blind_or.py --model openai/gpt-6.2-sol --out exp/judge/judge_gpt62sol_blind \
        --keys exp/judge/keys_judge2_round5.jsonl [--limit 20] [--workers 6] RUNS...

Writes results.jsonl with the fields of tools/judge_blind.py (actual_level, single_answer, grounded, toxic, correct, problems, ...),
plus judge_usage with the cost OpenRouter reports for each call. Resumable: items already in results.jsonl are skipped.
The key is read from OPENROUTER_API_KEY in the repo .env and never printed.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import judge_blind as jb  # noqa: E402
from result_index import load_indexed  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"


def key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("OPENROUTER_API_KEY missing in .env")


def call(model, prompt, effort, api_key):
    body = {"model": model, "messages": [{"role": "system", "content": jb.SYSTEM}, {"role": "user", "content": prompt}],
            "max_tokens": 12000, "reasoning": {"effort": effort}, "usage": {"include": True},
            "response_format": {"type": "json_schema", "json_schema": {"name": "item_review", "strict": True, "schema": jb.SCHEMA}}}
    r = requests.post(URL, headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=300)
    r.raise_for_status()
    d = r.json()
    if not d.get("choices"):
        raise RuntimeError(f"no choices: {str(d)[:200]}")
    return d


def record(meta, d, model, secs):
    ch = d["choices"][0]
    text = (ch.get("message") or {}).get("content") or ""
    try:
        ans = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        ans = None
    ok = isinstance(ans, dict) and ans.get("actual_level") in (1, 2, 3, 4) and isinstance(ans.get("options"), list) \
        and ch.get("finish_reason") in ("stop", "end_turn")
    u = d.get("usage") or {}
    rec = dict(meta, parse_ok=ok, stop_reason=ch.get("finish_reason"), seconds=secs, judge_model=model, protocol="key-blind",
               judge_usage={"calls": 1, "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0),
                            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                            "cost": u.get("cost")}, provider=d.get("provider"))
    if not ok:
        return dict(rec, actual_level=None, grounded=None, single_answer=None, toxic=None, note=str(text)[:300])
    correct = sorted({str(o.get("key", "")).strip().upper() for o in ans["options"] if o.get("status") == "correct"})
    major = [p.get("problem", "") for p in ans.get("problems") or [] if p.get("severity") == "major"]
    k = meta["key"]
    return dict(rec, actual_level=ans["actual_level"], single_answer=len(correct) == 1,
                grounded=bool(ans.get("answerable")) and k in correct and not major, toxic=bool(ans.get("toxic")),
                correct=correct, answerable=ans.get("answerable"), problems=ans.get("problems") or [], options=ans["options"],
                note=("; ".join(major) or ("" if correct == [k] else f"judged correct: {correct}, key {k}"))[:300])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keys", type=Path, required=True, help="JSONL of {run,template,idx}; judged in this order")
    ap.add_argument("--limit", type=int, default=None, help="judge at most this many items now (cost check)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = args.out / "results.jsonl"
    done = set(load_indexed(res, {r.name: r for r in args.runs}))
    rows = [json.loads(l) for l in args.keys.read_text(encoding="utf-8").splitlines() if l.strip()]
    want = {(r["run"], r["template"], r["idx"]): i for i, r in enumerate(rows)}
    todo = sorted((t for t in jb.pending_items(args.runs, {}, done) if t[0] in want), key=lambda t: want[t[0]])
    if args.limit:
        todo = todo[:args.limit]
    (args.out / "settings.json").write_text(json.dumps({
        "judge_model": args.model, "provider": "openrouter (chat completions, default routing)", "effort": args.effort,
        "protocol": "key-blind", "prompt": "tools/judge_blind.py PROMPT (unchanged)", "schema": "tools/judge_blind.py SCHEMA (strict)",
        "spec_prompts": str(jb.SPEC_PROMPTS.relative_to(ROOT)), "temperature": "API default (not set)",
        "runs": [str(r) for r in args.runs], "keys": str(args.keys)}, indent=2), encoding="utf-8")
    print(f"{len(done)} judged before, {len(todo)} to judge now")
    api_key = key()

    def one(job):
        k, meta, prompt = job
        for attempt in range(8):   # 2026-11-30: exponential backoff (OpenRouter 429s for the OpenAI model)
            try:
                t0 = time.time()
                d = call(args.model, prompt, args.effort, api_key)
                return k, meta, d, round(time.time() - t0, 2)
            except Exception as exc:
                print(f"!! {k}: {str(exc)[:160]} (attempt {attempt + 1})", flush=True)
                time.sleep(min(90, 4 * 2 ** attempt))
        return k, meta, None, 0

    cost = 0.0
    n = 0
    with res.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max(1, args.workers)) as ex:
        for k, meta, d, secs in ex.map(one, todo):
            if d is None:
                continue
            rec = record(meta, d, args.model, secs)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            cost += rec["judge_usage"].get("cost") or 0
            if n % 50 == 0 or args.limit:
                print(f"{n} judged, US${cost:.3f} so far (US${cost / n:.5f} per item)", flush=True)
    print(f"done: {n} items, US${cost:.3f}" + (f", US${cost / n:.5f} per item" if n else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
