# damida - 2026-11-05 - new: compare template adherence across models (same templates, 95% CI, rules broken)
# damida - 2026-11-06 - edit: templates with request errors (server down) are excluded and reported, not counted as format failures
# damida - 2026-11-06 - edit: runs can be labelled as label=path (same model on two machines would otherwise share a label)
# damida - 2026-11-06 - edit: --ignore-rules (sensitivity: count an attempt as following the template when only those rules broke)
# damida - 2026-11-09 - edit: --timeouts-as-failures (a client timeout = the model never finished its reply = failed attempt)
"""
Compare template format adherence of several runs. No LLM, no network.

    python tools/compare_models.py exp/fmt/qwen2.5_7b_schema exp/fmt/gemma3_mac_schema
    python tools/compare_models.py exp/fmt/* --md exp/fmt/comparison.md

Each argument is a run directory made by tools/run_format_matrix.sh (one sub-directory per template,
with format_log.jsonl and a .done marker). A run is labelled model[+fb] from its own log.

Fair comparison: by default only templates FINISHED in every run are used (--all uses everything each
run has). A generation call is the first attempt plus its retries; per call it reports
  first_try   the first reply already followed the template (the model on its own)
  final       a reply followed the template within the allowed attempts
and, over all attempts, how often each rule was broken. Rates carry a Wilson 95% interval, because a
few dozen calls per language cannot separate two models whose rates differ by a few points: when the
intervals overlap, do not call one model better.

Hardware, Ollama version and speed are NOT compared (different machines); only format adherence is.
"""
import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def rule_of(message: str) -> str:
    path, _, reason = message.partition(":")
    if path == "top":
        return "items != 1" if "exactly one" in reason else "top-level shape"
    if path == "parse":
        return "parse"
    last = path.split(".")[-1]
    if last.startswith("choices") or last == "choices":
        for key, name in (("duplicate", "options duplicate"), ("isAnswer", "answer count"),
                          ("options, template", "option count"), ("empty option", "option empty")):
            if key in reason:
                return name
        return "choices"
    if last.startswith("item["):
        last = path.split(".")[-2] if "." in path else last
    return last.split("[")[0]


def load_run(path):
    """{template: [call, ...]} for finished templates; a call is the list of its attempts."""
    runs, meta = {}, {}
    for log in sorted(glob.glob(str(Path(path) / "*" / "format_log.jsonl"))):
        d = Path(log).parent
        rows = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
        if not rows:
            continue
        calls = []
        for r in rows:
            if r["attempt"] == 1 or not calls:
                calls.append([])
            calls[-1].append(r)
        has_errors = any(r.get("error") and not (TIMEOUTS_FAIL and is_timeout(r)) for r in rows)
        runs[d.name] = {"calls": calls, "done": (d / ".done").exists() and not has_errors, "errors": has_errors}
        if has_errors:
            print(f"WARNING {path}/{d.name}: request errors in the log (server down?); template excluded", file=sys.stderr)
        meta = {"model": rows[0].get("model"), "mode": rows[0].get("format_mode"),
                "fb": bool(rows[0].get("retry_feedback")), "temperature": rows[0].get("temperature")}
    label = f"{meta.get('model')}{'+fb' if meta.get('fb') else ''}"
    return label, meta, runs


IGNORE = set()
TIMEOUTS_FAIL = False


def is_timeout(attempt):
    """Client timeout: the model kept generating past OLLAMA_TIMEOUT (seen with llama3.1:8b: >7200 s at ~5 tok/s,
    far beyond any normal reply), so with --timeouts-as-failures it is a failed attempt, not a server failure."""
    return "timed out" in str(attempt.get("error") or "").lower() or "timeout" in str(attempt.get("error") or "").lower()


def ok_of(attempt):
    """Attempt followed the template; with --ignore-rules, also when only the ignored rules were broken."""
    if attempt.get("ok"):
        return True
    v = attempt.get("violations") or []
    return bool(IGNORE) and bool(v) and all(rule_of(m) in IGNORE for m in v) and not attempt.get("error")


def summarise(templates):
    calls = [c for t in templates for c in t]
    n = len(calls)
    first = sum(ok_of(c[0]) for c in calls)
    final = sum(any(ok_of(a) for a in c) for c in calls)
    attempts = sum(len(c) for c in calls)
    rules = Counter()
    for c in calls:
        for a in c:
            for rule in {rule_of(v) for v in a.get("violations") or []}:
                rules[rule] += 1
            if is_timeout(a):
                rules["timeout (no reply)"] += 1
    return {"calls": n, "first": first, "final": final, "attempts": attempts, "rules": rules}


def pct(k, n):
    if not n:
        return "   -"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:3.0f}% [{100 * lo:3.0f}-{100 * hi:3.0f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (from run_format_matrix.sh)")
    ap.add_argument("--all", action="store_true", help="use every template a run has, not only those finished in all runs")
    ap.add_argument("--md", default=None, help="also write the tables to this Markdown file")
    ap.add_argument("--ignore-rules", nargs="+", default=[], metavar="RULE",
                    help='sensitivity check: do not count these rules as violations, e.g. --ignore-rules guessing')
    ap.add_argument("--timeouts-as-failures", action="store_true",
                    help="count a client timeout (model never finished its reply) as a failed attempt instead of "
                         "excluding the template; other request errors still exclude it")
    args = ap.parse_args()
    IGNORE.update(args.ignore_rules)
    global TIMEOUTS_FAIL
    TIMEOUTS_FAIL = args.timeouts_as_failures

    loaded = []
    for p in args.runs:
        custom = None
        if "=" in p and not Path(p).exists():
            custom, p = p.split("=", 1)
        if (Path(p) / "format_log.jsonl").exists() or not glob.glob(str(Path(p) / "*" / "format_log.jsonl")):
            continue
        label, meta, runs = load_run(p)
        label = custom or label
        loaded.append((label, meta, {t: v for t, v in runs.items() if v["done"]}))
    if not loaded:
        sys.exit("No finished templates found.")
    common = set.intersection(*(set(r) for _, _, r in loaded)) if not args.all else None

    out = []
    def emit(line=""):
        print(line)
        out.append(line)

    if IGNORE:
        emit(f"SENSITIVITY: rules ignored = {sorted(IGNORE)} (an attempt counts as following the template if only these rules broke)")
    emit("templates compared: " + (f"{len(common)} finished in every run" if common is not None else "all finished ones (not equal across runs)"))
    emit("rates are shown as % [95% Wilson interval]; overlapping intervals = no evidence of a difference\n")

    def pick(runs):
        keys = sorted(runs if common is None else common & set(runs))
        return [runs[k]["calls"] for k in keys], keys

    emit(f"{'run':24} {'calls':>5}  {'first try':16} {'final':16} {'att/call':>8}")
    sums = {}
    for label, meta, runs in loaded:
        tpls, _ = pick(runs)
        s = summarise(tpls); sums[label] = s
        emit(f"{label:24} {s['calls']:>5}  {pct(s['first'], s['calls']):16} {pct(s['final'], s['calls']):16} {s['attempts'] / max(s['calls'], 1):>8.2f}")

    emit("\nRules broken (share of attempts that broke each rule):")
    names = sorted({r for s in sums.values() for r in s["rules"]})
    emit(f"{'rule':18}" + "".join(f"{label[:22]:>24}" for label, _, _ in loaded))
    for rule in sorted(names, key=lambda r: -sum(s["rules"][r] for s in sums.values())):
        emit(f"{rule:18}" + "".join(f"{sums[l]['rules'][rule]:>6} ({100 * sums[l]['rules'][rule] / max(sums[l]['attempts'], 1):4.1f}%)".rjust(24)
                                    for l, _, _ in loaded))

    emit("\nPer language (final = within allowed attempts; first = first reply):")
    emit(f"{'lang':5}" + "".join(f"{label[:22]:>34}" for label, _, _ in loaded))
    for lang in ("en", "ja", "ko", "zhs", "zht"):
        cells = []
        for label, meta, runs in loaded:
            tpls = [v["calls"] for k, v in runs.items() if k.startswith(lang + "_") and (common is None or k in common)]
            s = summarise(tpls)
            cells.append(f"{s['first']}/{s['calls']} first, {s['final']}/{s['calls']} final" if s["calls"] else "-")
        emit(f"{lang:5}" + "".join(f"{c:>34}" for c in cells))

    emit("\nTemplates where runs differ most (calls that never followed the template):")
    diff = defaultdict(dict)
    for label, meta, runs in loaded:
        for k, v in runs.items():
            if common is None or k in common:
                diff[k][label] = sum(not any(ok_of(a) for a in c) for c in v["calls"])
    rows = sorted(diff.items(), key=lambda kv: -max(kv[1].values()))
    for k, byrun in rows[:8]:
        if max(byrun.values()):
            emit(f"  {k:18}" + "".join(f"  {l}: {byrun.get(l, '-')}" for l, _, _ in loaded))

    emit("\nTemperature / mode: " + "; ".join(f"{l}: T={m.get('temperature')}, mode={m.get('mode')}" for l, m, _ in loaded))
    if args.md:
        Path(args.md).write_text("```text\n" + "\n".join(out) + "\n```\n", encoding="utf-8")
        print(f"\nSaved {args.md}")


if __name__ == "__main__":
    main()
