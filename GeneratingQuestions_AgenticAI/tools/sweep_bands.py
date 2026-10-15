"""
Does the validator detect the PROJECT level (1-4) that we set?  Japanese.

    python tools/sweep_bands.py --models gemma4:12b gemma4:e4b --output-dir exp/sweep_bands

Every ground-truth word (ja: 5 JLPT words + 3 easy words; other languages: --items file) is shown to the reviewer claimed at each
of the project levels 1-4, with the word list ON and OFF. Expected: accept ONLY at the word's
true project level, reject at every other level. True levels come from where the exam placed
the word, mapped through the proposed bands in validator/vocab.py (N5->1, N4->2, N3/N2->3,
N1->4; easy words -> 1).

The prompt the reviewer sees names the level with the supervisor's own wording
(loc/prompts), e.g. "Level 3 (CEFR B / JLPT N3-N2)". With the list ON it also receives the
code's band facts (above_level / below_level / compound_unknown / not found).

What to read in the result (per model):
  true accept        accept at the true level (want high)
  too hard / too easy  reject when the claim is below / above the word's real level
  code baseline      what the CODE alone would decide from vocab_flag (list ON rows):
                     right / wrong / abstain (unknown). No LLM involved.
  LLM on unknown     the LLM's accuracy on exactly the rows where the code abstains.
                     This is the only place the LLM can add something the code cannot.

Resumable: a model with an existing result file is skipped unless --force. A model that is
not pulled on the server is skipped. Nothing here edits item files or touches git.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from validator.evaluator import evaluate_item  # noqa: E402
from review_levels import StubLLM, as_item  # noqa: E402

TRUE_LEVEL = {"N5": 1, "N4": 2, "N3": 3, "N2": 3, "N1": 4}
# The supervisor's wording from loc/prompts/<lang>/level{n}_reading.txt (level 1 is left
# untouched: its prompt already says "ACTFL Novice / Level 1").
LABELS = {
    "ja": {1: None,
           2: "Level 2 (CEFR Band A / A1 & A2)",
           3: "Level 3 (CEFR Band B / JLPT N3-N2)",
           4: "Level 4 (CEFR Band C / JLPT N1+)"},
    "en": {1: None,
           2: "Level 2 (CEFR Band A equivalent)",
           3: "Level 3 (CEFR Band B / Intermediate equivalent)",
           4: "Level 4 (CEFR Band C / Advanced equivalent)"},
    "ko": {1: None,
           2: "Level 2 (CEFR Band A / TOPIK I Level 2 equivalent)",
           3: "Level 3 (CEFR Band B / TOPIK II Level 3-4 equivalent)",
           4: "Level 4 (CEFR Band C / TOPIK II Level 5-6 equivalent)"},
    "zh": {1: None,
           2: "Level 2 (CEFR Band A / HSK 2.0 levels 3-4 and TOCFL Band A)",
           3: "Level 3 (CEFR Band B / HSK 2.0 levels 5-6 and TOCFL Band B)",
           4: "Level 4 (CEFR Band C / HSK 3.0 levels 7-9 and TOCFL Band C)"},
}
LANG_NAME = {"ja": "Japanese", "en": "English", "ko": "Korean", "zh": "Chinese"}


def list_level(d, lang):
    """The word's level on the language's own scale (N5, A2, TOPIK3, TOCFL-4 ...)."""
    for key in ("list_level", "cefr_level", "topik_level", "tocfl_level"):
        if d.get(key):
            return d[key]
    tail = d["id"].rsplit("_", 1)[-1]
    if tail in TRUE_LEVEL:                    # ja exam ground truth: ja_lvl_N5 ...
        return tail
    if "_easy_" in d["id"]:                   # ja easy words (学校, 水, 先生) are N5
        return "N5"
    return None


def accept_levels(d, lang):
    """
    Project levels whose band contains the word. Bands overlap under the supervisor's mapping
    (e.g. an N5 word is right for both L1 and L2), so this is a set, not a single level.
    """
    from validator.vocab import LEVEL_BANDS, _RANK
    lv = list_level(d, lang)
    if lv is None or lv not in _RANK[lang]:
        return []
    r = _RANK[lang][lv]
    out = []
    for level, (floor, ceil) in sorted(LEVEL_BANDS[lang].items()):
        lo = _RANK[lang][floor] if floor else -1
        if lo <= r <= _RANK[lang][ceil]:
            out.append(level)
    return out


def build_calls(files, lists, lang):
    items = []
    for f in files:
        items += json.loads(Path(f).read_text(encoding="utf-8"))["items"]
    calls = []
    for d in items:
        ok = accept_levels(d, lang)
        if not ok:
            print(f"  skipping {d['id']}: no list level / outside the bands", flush=True)
            continue
        t = ok[0]
        for claim in (1, 2, 3, 4):
            for lst in lists:
                rel = "true" if claim in ok else ("too_hard" if claim < t else "too_easy")
                calls.append(dict(item=d["id"], d=d, true=t, accept=ok, claim=claim, rel=rel, list=lst,
                                  expected="accept" if claim in ok else "reject"))
    return calls


def warm_up(llm, model):
    """
    Load the model before timing starts. The tunnel cuts a request at about 60 s, but the
    server keeps loading after the cut, so a second try usually succeeds.
    """
    client = llm.client.with_options(max_retries=0, timeout=180)
    for attempt in range(1, 5):
        t0 = time.perf_counter()
        try:
            client.chat.completions.create(model=model, max_tokens=8,
                                           messages=[{"role": "user", "content": "Say OK."}])
            print(f"  warm-up ok after {time.perf_counter() - t0:.1f}s (attempt {attempt})", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  warm-up attempt {attempt} failed after {time.perf_counter() - t0:.1f}s: "
                  f"{type(exc).__name__}", flush=True)
    return False


def pulled_models(llm):
    try:
        return {m.id for m in llm.client.models.list().data}
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not list models on the server: {exc}; will try each model anyway)")
        return None


def frac(rows, pred):
    sel = [r for r in rows if pred(r)]
    return (sum(r["verdict"] == r["expected"] for r in sel) / len(sel)) if sel else None


def code_decision(r):
    """What the code alone says for a list-ON row: accept / reject / None (abstain)."""
    f = r["vocab_flag"]
    if f == "ok":
        return "accept"
    if f in ("above_level", "below_level"):
        return "reject"
    return None


def summarize(model, rows):
    good = [r for r in rows if r["verdict"] != "error"]
    on = [r for r in good if r["list"]]

    def c(r, lst, rel):
        return r["list"] == lst and r["rel"] == rel
    code_rows = [r for r in rows if r["list"]]
    decided = [r for r in code_rows if code_decision(r)]
    unknown = [r for r in good if r["list"] and not code_decision(r)]
    secs = [r["seconds"] for r in rows]
    toks = [r["tokens"] for r in rows if r["tokens"] is not None]
    return {
        "model": model, "calls": len(rows), "errors": len(rows) - len(good),
        "true_accept_on": frac(good, lambda r: c(r, True, "true")),
        "true_accept_off": frac(good, lambda r: c(r, False, "true")),
        "too_hard_reject_on": frac(good, lambda r: c(r, True, "too_hard")),
        "too_hard_reject_off": frac(good, lambda r: c(r, False, "too_hard")),
        "too_easy_reject_on": frac(good, lambda r: c(r, True, "too_easy")),
        "too_easy_reject_off": frac(good, lambda r: c(r, False, "too_easy")),
        "code_right": sum(code_decision(r) == r["expected"] for r in decided),
        "code_wrong": sum(code_decision(r) != r["expected"] for r in decided),
        "code_abstain": len(code_rows) - len(decided),
        "llm_on_unknown_n": len(unknown),
        "llm_on_unknown_correct": (sum(r["verdict"] == r["expected"] for r in unknown) / len(unknown))
        if unknown else None,
        "sec_per_call_median": round(statistics.median(secs), 2) if secs else None,
        "tokens_per_call_mean": round(statistics.mean(toks)) if toks else None,
    }


def pct(x):
    return "  -  " if x is None else f"{100 * x:4.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--lists", choices=("both", "on", "off"), default="both")
    ap.add_argument("--lang", default="ja", choices=sorted(LABELS))
    ap.add_argument("--output-dir", default=None, help="default: exp/sweep_bands (ja) or exp/sweep_bands_<lang>")
    ap.add_argument("--items", nargs="+", default=None,
                    help="item files (ja default: the two ground-truth files; other languages: required)")
    ap.add_argument("--prompt-file", default=None,
                    help="reviewer prompt to use instead of validator/prompts/<lang>/level1_evaluate.txt; "
                         "{language} is filled in. Use the same file for every language to compare them.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    lists = {"both": (True, False), "on": (True,), "off": (False,)}[args.lists]
    if args.items is None:
        if args.lang != "ja":
            sys.exit(f"--items is required for --lang {args.lang}")
        args.items = ["exp/groundtruth/ja_items_levels.json", "exp/groundtruth/ja_items_easy.json"]
    calls = build_calls(args.items, lists, args.lang)
    prompt_text = None
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8").replace("{language}", LANG_NAME[args.lang])
    out = Path(args.output_dir or ("exp/sweep_bands" if args.lang == "ja" else f"exp/sweep_bands_{args.lang}"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(calls)} calls per repeat x {args.repeats} = {len(calls) * args.repeats} calls per model", flush=True)

    summaries = []
    for mi, model in enumerate(args.models, 1):
        path = out / (model.replace(":", "_").replace("/", "_") + ".json")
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
            print(f"\n=== model {mi}/{len(args.models)}: {model} (warming up) ===", flush=True)
            if not warm_up(llm, model):
                print(f"[{model}] could not be loaded; skipping. Check the tunnel URL and the Kaggle log.", flush=True)
                continue
        print(f"\n=== model {mi}/{len(args.models)}: {model} ===", flush=True)
        rows, n, total = [], 0, len(calls) * args.repeats
        stop = False
        for rep in range(args.repeats):
            for c in calls:
                n += 1
                before = getattr(llm, "usage", {}).get("total_tokens", 0)
                t0 = time.perf_counter()
                res = evaluate_item(llm, as_item(c["d"]), args.lang, c["claim"], prompt_level=1,
                                    use_vocab=c["list"], level_label=LABELS[args.lang][c["claim"]],
                                    prompt_text=prompt_text)
                secs = time.perf_counter() - t0
                used = getattr(llm, "usage", {}).get("total_tokens", 0) - before
                rows.append({"item": c["item"], "true_level": c["true"], "accept_levels": c["accept"], "claimed": c["claim"],
                             "rel": c["rel"], "list": c["list"], "run": rep + 1, "expected": c["expected"],
                             "verdict": res["verdict"], "reason": res["reason"],
                             "vocab_flag": res.get("vocab_flag"), "needs_review": res.get("needs_review"), "review_reasons": res.get("review_reasons"), "seconds": round(secs, 2),
                             "tokens": used if used else None})
                print(f"[{model} {n}/{total}] {c['item']:15} ok L{c['accept']} claim L{c['claim']} "
                      f"list={'on ' if c['list'] else 'off'} flag={str(res.get('vocab_flag')):11} "
                      f"-> {res['verdict']:6} ({secs:.1f}s)", flush=True)
                if n == 4 and all(r["verdict"] == "error" for r in rows):
                    print(f"[{model}] first 4 calls all failed; giving up on this model", flush=True)
                    stop = True
                    break
            if stop:
                break
        path.write_text(json.dumps({"model": model, "args": vars(args), "rows": rows},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append(summarize(model, rows))

    if not summaries:
        print("nothing ran")
        return
    cols = list(summaries[0].keys())
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summaries)
    (out / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'model':14} | true accept on/off | too hard rej on/off | too easy rej on/off | "
          f"code R/W/abstain | LLM on unknown | err  s/call  tok")
    for s in summaries:
        print(f"{s['model']:14} |  {pct(s['true_accept_on'])}/{pct(s['true_accept_off'])}    |"
              f"   {pct(s['too_hard_reject_on'])}/{pct(s['too_hard_reject_off'])}     |"
              f"   {pct(s['too_easy_reject_on'])}/{pct(s['too_easy_reject_off'])}     |"
              f" {s['code_right']:>3}/{s['code_wrong']}/{s['code_abstain']:<3}      |"
              f" {pct(s['llm_on_unknown_correct'])} (n={s['llm_on_unknown_n']}) |"
              f" {s['errors']:>3}  {s['sec_per_call_median']}  {s['tokens_per_call_mean']}")
    print(f"\nSaved per-model files, summary.csv and summary.json in {out}")


if __name__ == "__main__":
    main()
