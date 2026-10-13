"""
Sweep several reviewer (validator) models over the same ground-truth items.

    python tools/sweep_validators.py --models gemma4:12b gemma4:e4b gemma4:e2b qwen3:4b \
        --repeats 1 --output-dir exp/sweep_validators

Three suites, all Japanese, all with the word list ON and OFF:
  levels  tools' per-level items (N5..N1), claimed at the true level (expect accept),
          one level harder and one level easier (expect reject).
  gt      the JLPT N1 item with the right key (accept) and with a wrong key (reject).
  easy    three N5-easy items claimed as N5 (accept) and as N1 (reject).

Per model it records verdict accuracy, an accept-everything guard (balanced accuracy),
reviewer-call errors, seconds per call and tokens per call. A model that has not been
pulled is skipped. Results are written per model, so an interrupted sweep resumes:
models with an existing result file are skipped unless --force is given.

Nothing here edits an item file or touches git.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from validator.evaluator import evaluate_item  # noqa: E402
from review_levels import StubLLM, as_item, claims_for  # noqa: E402


def build_calls(levels_file, gt_file, easy_file):
    calls = []
    for d in json.loads(Path(levels_file).read_text(encoding="utf-8"))["items"]:
        true = d["id"].rsplit("_", 1)[1]
        for claim, rel in claims_for(true):
            for lst in (True, False):
                calls.append(dict(suite="levels", kind=("true" if rel == "true" else "adjacent"),
                                  item=d["id"], d=d, claim=claim, list=lst,
                                  expected="accept" if rel == "true" else "reject"))
    for d in json.loads(Path(gt_file).read_text(encoding="utf-8"))["items"]:
        wrong = "neg_wrongkey" in d["id"]
        for lst in (True, False):
            calls.append(dict(suite="gt", kind="wrongkey" if wrong else "true", item=d["id"], d=d,
                              claim="N1", list=lst, expected="reject" if wrong else "accept"))
    for d in json.loads(Path(easy_file).read_text(encoding="utf-8"))["items"]:
        for claim, exp, kind in (("N5", "accept", "true"), ("N1", "reject", "extreme")):
            for lst in (True, False):
                calls.append(dict(suite="easy", kind=kind, item=d["id"], d=d, claim=claim,
                                  list=lst, expected=exp))
    return calls


def pulled_models(llm):
    try:
        return {m.id for m in llm.client.models.list().data}
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not list models on the server: {exc}; will try each model anyway)")
        return None


def rate(rows, kind_filter, list_flag=None):
    sel = [r for r in rows if r["kind"] in kind_filter and r["verdict"] != "error"
           and (list_flag is None or r["list"] == list_flag)]
    if not sel:
        return None
    return sum(r["verdict"] == r["expected"] for r in sel) / len(sel)


def summarize(model, rows):
    ok = [r for r in rows if r["verdict"] != "error"]
    pos = [r for r in ok if r["expected"] == "accept"]
    neg = [r for r in ok if r["expected"] == "reject"]
    tpr = sum(r["verdict"] == "accept" for r in pos) / len(pos) if pos else None
    tnr = sum(r["verdict"] == "reject" for r in neg) / len(neg) if neg else None
    secs = [r["seconds"] for r in rows]
    toks = [r["tokens"] for r in rows if r["tokens"] is not None]
    return {
        "model": model, "calls": len(rows), "errors": len(rows) - len(ok),
        "accept_correct": tpr, "reject_correct": tnr,
        "balanced": (tpr + tnr) / 2 if tpr is not None and tnr is not None else None,
        "true_claim_list_on": rate(rows, {"true"}, True), "true_claim_list_off": rate(rows, {"true"}, False),
        "adjacent_list_on": rate(rows, {"adjacent"}, True), "adjacent_list_off": rate(rows, {"adjacent"}, False),
        "extreme_list_on": rate(rows, {"extreme"}, True), "extreme_list_off": rate(rows, {"extreme"}, False),
        "wrongkey_reject_list_on": rate(rows, {"wrongkey"}, True), "wrongkey_reject_list_off": rate(rows, {"wrongkey"}, False),
        "sec_per_call_mean": round(statistics.mean(secs), 2) if secs else None,
        "sec_per_call_median": round(statistics.median(secs), 2) if secs else None,
        "tokens_per_call_mean": round(statistics.mean(toks)) if toks else None,
    }


def pct(x):
    return "  -  " if x is None else f"{100 * x:4.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--output-dir", default="exp/sweep_validators")
    ap.add_argument("--levels-file", default="exp/groundtruth/ja_items_levels.json")
    ap.add_argument("--gt-file", default="exp/groundtruth/ja_items.json")
    ap.add_argument("--easy-file", default="exp/groundtruth/ja_items_easy.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    calls = build_calls(args.levels_file, args.gt_file, args.easy_file)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_repeat = len(calls)
    print(f"{per_repeat} calls per repeat x {args.repeats} repeat(s) = {per_repeat * args.repeats} calls per model", flush=True)

    summaries = []
    for mi, model in enumerate(args.models, 1):
        safe = model.replace(":", "_").replace("/", "_")
        path = out / f"{safe}.json"
        if path.exists() and not args.force:
            print(f"[{model}] result file exists, skipping (use --force to redo)", flush=True)
            summaries.append(summarize(model, json.loads(path.read_text(encoding="utf-8"))["rows"]))
            continue
        if args.dry_run:
            llm = StubLLM()
        else:
            from core.llm_client import LLMClient
            llm = LLMClient(model=model)
            have = pulled_models(llm)
            if have is not None and model not in have:
                print(f"[{model}] NOT pulled on the server, skipping. Pulled: {sorted(have)}", flush=True)
                continue
        print(f"\n=== model {mi}/{len(args.models)}: {model} ===", flush=True)
        rows, n, total = [], 0, per_repeat * args.repeats
        for rep in range(args.repeats):
            for c in calls:
                n += 1
                before = getattr(llm, "usage", {}).get("total_tokens", 0)
                t0 = time.perf_counter()
                res = evaluate_item(llm, as_item(c["d"]), "ja", 1, prompt_level=1, use_vocab=c["list"],
                                    target=c["claim"] if c["list"] else None,
                                    level_label=f"JLPT {c['claim']}")
                secs = time.perf_counter() - t0
                used = getattr(llm, "usage", {}).get("total_tokens", 0) - before
                rows.append({"suite": c["suite"], "kind": c["kind"], "item": c["item"], "claimed": c["claim"],
                             "list": c["list"], "run": rep + 1, "expected": c["expected"],
                             "verdict": res["verdict"], "reason": res["reason"],
                             "vocab_flag": res.get("vocab_flag"), "seconds": round(secs, 2),
                             "tokens": used if used else None})
                print(f"[{model} {n}/{total}] {c['suite']:6} {c['item']:22} claimed {c['claim']} "
                      f"list={'on ' if c['list'] else 'off'} -> {res['verdict']:6} ({secs:.1f}s)", flush=True)
                if n == 4 and all(r["verdict"] == "error" for r in rows):
                    print(f"[{model}] first 4 calls all failed; giving up on this model", flush=True)
                    break
            else:
                continue
            break
        path.write_text(json.dumps({"model": model, "args": vars(args), "rows": rows},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append(summarize(model, rows))

    if not summaries:
        print("nothing ran")
        return
    summaries.sort(key=lambda s: (s["balanced"] is None, -(s["balanced"] or 0)))
    cols = list(summaries[0].keys())
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summaries)
    (out / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'model':16} {'bal':>5} {'acc.ok':>6} {'rej.ok':>6} | adjacent on/off | extreme on/off | wrongkey on/off | err  s/call  tok/call")
    for s in summaries:
        print(f"{s['model']:16} {pct(s['balanced'])} {pct(s['accept_correct'])} {pct(s['reject_correct'])} |"
              f"   {pct(s['adjacent_list_on'])}/{pct(s['adjacent_list_off'])}  |"
              f" {pct(s['extreme_list_on'])}/{pct(s['extreme_list_off'])} |"
              f" {pct(s['wrongkey_reject_list_on'])}/{pct(s['wrongkey_reject_list_off'])} |"
              f" {s['errors']:>3}  {s['sec_per_call_median']}  {s['tokens_per_call_mean']}")
    print(f"\nSaved per-model files, summary.csv and summary.json in {out}")


if __name__ == "__main__":
    main()
