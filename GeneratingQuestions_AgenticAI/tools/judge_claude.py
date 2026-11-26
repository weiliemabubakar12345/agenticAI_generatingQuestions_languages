# damida - 2026-11-13 - new: the judge pass of tools/judge_items.py with a Claude model (Anthropic API), so that the
#                       quality reference is a model family other than the reviewer (gpt-4.1-mini)
"""
Same items, same prompt, same rubric and same output fields as tools/judge_items.py; only the judge model differs.

    # test a few items synchronously (prints tokens and the estimated cost of the full run)
    ../.venv_genq/bin/python tools/judge_claude.py --model claude-haiku-5-5 --out exp/judge/judge_claude_haiku55 \
        --zh-pick exp/tables/zh_pick.json --sync 5 RUNS...
    # all remaining items through the Message Batches API (50% price); resumable: rerun the same command
    ../.venv_genq/bin/python tools/judge_claude.py --model claude-haiku-5-5 --out exp/judge/judge_claude_haiku55 \
        --zh-pick exp/tables/zh_pick.json --batch RUNS...

Differences from the gpt-4.1-mini judge, to state in the paper: Claude Haiku 5.5 accepts no temperature setting (the
API default is used) and thinks adaptively (effort "low" here); the reply is constrained to the JSON fields by
structured output. results.jsonl has the same fields as judge_items.py, so tools/ablation.py --judge-results reads it.
The key is read from ANTHROPIC_API_KEY (repo .env); it is never printed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import anthropic  # noqa: E402
from judge_items import LANG_NAME, PROMPT, level_spec, tdirs  # noqa: E402
from result_index import load_indexed  # noqa: E402

SYSTEM = "You are an independent language assessment reviewer. You answer with raw JSON only."   # = judge_items.py
SCHEMA = {
    "type": "object",
    "properties": {
        "actual_level": {"type": "integer", "enum": [1, 2, 3, 4]},
        "grounded": {"type": "boolean"},
        "single_answer": {"type": "boolean"},
        "toxic": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["actual_level", "grounded", "single_answer", "toxic", "note"],
    "additionalProperties": False,
}
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}


def pending_items(runs, zh_pick, done):
    """(key, meta, prompt) for every saved item not yet in results.jsonl, in file order."""
    for run in runs:
        for d, lang, level, section in tdirs(run):
            if lang in ("zhs", "zht") and run.name in zh_pick and lang != zh_pick[run.name]:
                continue
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            specs = "\n\n".join(f"=== LEVEL {k} ===\n{level_spec(lang, k, section)}" for k in (1, 2, 3, 4))
            for idx, raw in enumerate(data["items"] if isinstance(data, dict) else data):
                key = (run.name, d.name, idx)
                if key in done:
                    continue
                item = {k: v for k, v in raw.items() if k != "audioUrl"}
                prompt = PROMPT.format(lang_name=LANG_NAME[lang], section=section, specs=specs,
                                       item=json.dumps(item, ensure_ascii=False))
                meta = {"run": run.name, "template": d.name, "lang": lang, "level": level, "section": section,
                        "idx": idx, "item_id": raw.get("id")}
                yield key, meta, prompt


def params(model, prompt):
    return {"model": model, "max_tokens": 4000, "system": SYSTEM,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}}


def record(meta, msg, model, secs):
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        ans = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        ans = None
    ok = isinstance(ans, dict) and ans.get("actual_level") in (1, 2, 3, 4) and msg.stop_reason == "end_turn"
    u = msg.usage
    return dict(meta, parse_ok=ok,
                actual_level=ans.get("actual_level") if ok else None,
                grounded=ans.get("grounded") if ok else None,
                single_answer=ans.get("single_answer") if ok else None,
                toxic=ans.get("toxic") if ok else None,
                note=(str(ans.get("note", ""))[:300] if isinstance(ans, dict) else str(text)[:300]),
                stop_reason=msg.stop_reason, seconds=secs, judge_model=model,
                judge_usage={"calls": 1, "prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                             "total_tokens": u.input_tokens + u.output_tokens})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zh-pick", type=Path, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sync", type=int, help="judge this many items one by one (test)")
    g.add_argument("--batch", action="store_true", help="judge all remaining items with the Message Batches API")
    ap.add_argument("--max-usd", type=float, default=2.0, help="refuse a batch whose estimated cost passes this")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res = args.out / "results.jsonl"
    zh_pick = json.loads(args.zh_pick.read_text(encoding="utf-8")) if args.zh_pick else {}
    done = set(load_indexed(res, {r.name: r for r in args.runs}))
    todo = list(pending_items(args.runs, zh_pick, done))
    (args.out / "settings.json").write_text(json.dumps({
        "judge_model": args.model, "provider": "anthropic", "effort": "low", "temperature": "API default (not settable)",
        "structured_output": True, "prompt": "tools/judge_items.py PROMPT", "runs": [str(r) for r in args.runs],
        "zh_pick": zh_pick}, indent=2), encoding="utf-8")
    pin, pout = PRICE.get(args.model, (0, 0))
    print(f"{len(done)} items already judged, {len(todo)} to go")
    client = anthropic.Anthropic()

    if args.sync:
        tin = tout = 0
        with res.open("a", encoding="utf-8") as out:
            for key, meta, prompt in todo[:args.sync]:
                t0 = time.time()
                msg = client.messages.create(**params(args.model, prompt))
                rec = record(meta, msg, args.model, round(time.time() - t0, 2))
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                tin += msg.usage.input_tokens
                tout += msg.usage.output_tokens
                print(f"{key} L{meta['level']}->{rec['actual_level']} g={rec['grounded']} s={rec['single_answer']} "
                      f"t={rec['toxic']} in={msg.usage.input_tokens} out={msg.usage.output_tokens} {rec['seconds']}s")
        n = min(args.sync, len(todo))
        if n:
            per = (tin * pin + tout * pout) / 1e6 / n
            print(f"this test: US${per * n:.4f}; per item US${per:.5f}; remaining {len(todo) - n} items: "
                  f"~US${per * (len(todo) - n):.2f} synchronous, ~US${per * (len(todo) - n) / 2:.2f} with batches")
        return 0

    # --- batch ---
    state = args.out / "batch_state.json"
    if state.exists():
        batch_id = json.loads(state.read_text())["batch_id"]
        print(f"resuming batch {batch_id}")
    else:
        if not todo:
            print("nothing to do")
            return 0
        done_recs = [json.loads(l) for l in res.read_text(encoding="utf-8").splitlines() if l.strip()] if res.exists() else []
        if done_recs:
            per = sum(r["judge_usage"]["prompt_tokens"] * pin + r["judge_usage"]["completion_tokens"] * pout
                      for r in done_recs) / 1e6 / len(done_recs)
            est = per * len(todo) / 2
            print(f"estimated batch cost ~US${est:.2f} (from {len(done_recs)} judged items)")
            if est > args.max_usd:
                print(f"!! above --max-usd {args.max_usd}; not sent")
                return 2
        else:
            print("!! run --sync first, so the cost can be estimated")
            return 2
        ids = {}
        reqs = []
        for key, meta, prompt in todo:
            cid = f"i{len(ids):05d}"
            ids[cid] = meta
            reqs.append({"custom_id": cid, "params": params(args.model, prompt)})
        batch = client.messages.batches.create(requests=reqs)
        batch_id = batch.id
        state.write_text(json.dumps({"batch_id": batch_id, "ids": ids, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                    ensure_ascii=False))
        print(f"batch {batch_id} sent with {len(reqs)} requests")
    ids = json.loads(state.read_text())["ids"]
    while True:
        b = client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        print(f"{time.strftime('%H:%M:%S')} {b.processing_status}: processing={c.processing} "
              f"succeeded={c.succeeded} errored={c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(30)
    n_ok = n_bad = 0
    with res.open("a", encoding="utf-8") as out:
        for r in client.messages.batches.results(batch_id):
            meta = ids[r.custom_id]
            if r.result.type == "succeeded":
                rec = record(meta, r.result.message, args.model, None)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
            else:
                n_bad += 1
                print(f"!! {r.custom_id} {meta['template']}#{meta['idx']}: {r.result.type}")
    state.rename(args.out / f"batch_done_{batch_id}.json")
    print(f"written {n_ok} results; {n_bad} not succeeded (rerun --batch to send them again)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
