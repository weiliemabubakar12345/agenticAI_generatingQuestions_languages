# damida - 2026-11-05 - new: format adherence per model / mode / language / level from format_log.jsonl
# damida - 2026-11-05 - edit: --retry-feedback passed through (optional, default off)
"""
Summarise template format adherence from one or more runs. No LLM, no network.

    python tools/score_format.py exp/fmt_qwen exp/fmt_gemma
    python tools/score_format.py exp/fmt_* --csv exp/format_scores.csv

Reads <dir>/format_log.jsonl (written by agents/level_generators/template_request.py; one line per
attempt). A generation call starts at attempt 1 and ends at the first attempt that follows the
template, or after the last allowed attempt. Per (model, format mode, lang, level, section):

  calls         generation calls
  first_try     share of calls whose FIRST reply already followed the template (the model alone)
  parse/struct/contract  share of ALL attempts passing each layer (see validator/format_check.py)
  final         share of calls that ended with a template reply (after retries)
  attempts      mean attempts per call (a cost proxy: every retry is a paid call)
  ctx_full      attempts where prompt + reply filled Ollama's num_ctx (prompt start may be lost)
  top violation the most frequent rule broken, with item indexes removed

In legacy mode a reply is used even when it breaks the template, so "final" is not computed there.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(dirs):
    rows = []
    for d in dirs:
        path = Path(d) / "format_log.jsonl"
        if not path.exists():
            print(f"skipping {d}: no format_log.jsonl", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def calls_of(rows):
    """Group consecutive attempts of one generation call (attempt 1 opens a new call)."""
    calls = []
    for r in rows:
        if r["attempt"] == 1 or not calls:
            calls.append([])
        calls[-1].append(r)
    return calls


def violation_kind(message: str) -> str:
    path, _, reason = message.partition(":")
    path = re.sub(r"\[\d+\]", "", path)
    if path in ("top", "parse"):
        return f"{path}: {reason.strip()[:50]}"
    return path


def share(xs):
    return sum(xs) / len(xs) if xs else None


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("model"), (r.get("format_mode") or "") + ("+fb" if r.get("retry_feedback") else ""), r.get("lang"), r.get("level"), r.get("section"))].append(r)
    out = []
    for (model, mode, lang, level, section), rs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        calls = calls_of(rs)
        kinds = Counter(violation_kind(v) for r in rs for v in r.get("violations") or [])
        errors = sum(1 for r in rs if r.get("error"))
        out.append({
            "model": model, "format_mode": mode, "lang": lang, "level": level, "section": section,
            "calls": len(calls), "attempts_total": len(rs), "request_errors": errors,
            "first_try": share([c[0].get("ok", False) for c in calls]),
            "parse": share([r.get("parse_ok", False) for r in rs]),
            "structure": share([r.get("structure_ok", False) for r in rs]),
            "contract": share([r.get("contract_ok", False) for r in rs]),
            "final": None if mode.startswith("legacy") else share([any(a.get("ok") for a in c) for c in calls]),
            "attempts_per_call": round(len(rs) / len(calls), 2) if calls else None,
            "context_full": sum(1 for r in rs if r.get("context_full")),
            "top_violation": f"{kinds.most_common(1)[0][0]} ({kinds.most_common(1)[0][1]})" if kinds else "",
        })
    return out


def pct(x):
    return "   - " if x is None else f"{100 * x:4.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="run output directories (each with format_log.jsonl)")
    ap.add_argument("--csv", default=None, help="also write the table to this CSV file")
    args = ap.parse_args()

    rows = load(args.dirs)
    if not rows:
        sys.exit("No format_log.jsonl rows found.")
    table = summarise(rows)

    print(f"{'model':22} {'mode':6} {'lang':4} {'L':1} {'section':9} {'calls':>5} | first  parse struct contr final | att  ctx  top violation")
    for s in table:
        print(f"{str(s['model'])[:22]:22} {s['format_mode']:6} {s['lang']:4} {s['level']} {s['section']:9} {s['calls']:>5} |"
              f"{pct(s['first_try'])} {pct(s['parse'])} {pct(s['structure'])} {pct(s['contract'])} {pct(s['final'])} |"
              f" {s['attempts_per_call']:<4} {s['context_full']:<4} {s['top_violation']}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()
