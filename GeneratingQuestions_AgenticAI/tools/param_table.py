# damida - 2026-11-11 - new: parameter table for the paper (rows = parameters, columns = language x level, one table per model)
"""
Build the parameter tables of the paper from the finished runs, reusing the repo's own code:

  Struct Compliance (first / final)  tools/compare_models.py load_run + summarise (timeouts = failed attempts)
  Tokens / item, Latency, Throughput, Time/Token   usage + seconds in format_log.jsonl (all attempts)
  Copy of template example (%)       tools/analyze_items.py collect_template_examples + evaluate_item["leaked"]
  BLEU / ROUGE-L vs template         stimulus (analyze_items.get_stimulus_text) vs the "description" examples of the
                                     template file it came from; sacrebleu sentence BLEU (char tokens for ja/zh),
                                     ROUGE-L F1 = best match over the examples
  Hallucination rate (%)             validator.vocab.item_facts + flag (the code gate of the validator):
                                     share of items flagged above_level or below_level
  Code gate unknown (%)              share of items the word list cannot decide (shown so the
                                     hallucination rate is read correctly)
  Exact Match, Macro F1, Toxicity,   tools/judge_items.py results (one independent judge pass; rubric = the four
  Win Rate vs qwen2.5:7b             level specifications of the current templates); see that file for definitions.
                                     Macro F1 needs all four levels, so it is computed per language (4x4 matrix of
                                     claimed vs judged level); each level column shows that level's F1.
  Hallucination rate                 code gate (out-of-level word, wrong reading key) OR judge (key not grounded,
                                     not exactly one defensible answer), share of judged items
  LLM-Judge Faithfulness (%)         share of items the reviewer accepted (tools/validate_existing.py results)
  Validator latency / tokens         seconds and reviewer tokens per item (same results file)
  Token price                        generation tokens (prompt, completion; all attempts) x --price list prices
  Peak VRAM                          --vram: Ollama /api/ps size_vram of the model loaded at num_ctx 16384

    python tools/param_table.py --validate-results exp/validate/reviewer_gemma3_12b/results.jsonl \
        --out exp/tables  qwen=exp/fmt/qwen2.5_7b_schema llama=exp/fmt/llama3.1_8b_schema_primary \
        granite=exp/fmt/granite3.3_8b_schema aya=exp/fmt/aya-expanse_8b_schema

Columns combine listening + reading of one language and level. Writes <out>/<label>.csv and prints
the tables. Parameters without data yet are printed as "n/a".
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import compare_models  # noqa: E402
import analyze_items  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402
from result_index import load_indexed  # noqa: E402
from sacrebleu.metrics import BLEU  # noqa: E402
import re  # noqa: E402

CHAR_LANGS = {"ja", "zhs", "zht"}

# Script check for zhs / zht items (OpenCC character tables, as utils/chinese_converter uses).
# SHARED: characters OpenCC s2t rewrites although they are standard in Traditional text too (e.g. 吃 -> 喫).
SHARED_TRAD = set("吃干于台才里面后只系了周范松谷云斗冲制志准凶卷游症沈御咸泛姜板蒙佣历朴杰扎征注幸签秋党吁致伙")
try:
    import opencc as _occ
    _S2T, _T2S = _occ.OpenCC("s2t"), _occ.OpenCC("t2s")
except Exception:  # noqa: BLE001
    _S2T = _T2S = None


def script_ok(item: dict, lang: str):
    """True if every character fits the requested script (zht: no Simplified-only character; zhs: no
    Traditional-only character). None for other languages or without OpenCC."""
    if lang not in ("zhs", "zht") or _S2T is None:
        return None
    text = "".join([item.get("text") or "", item.get("question") or ""] +
                   [o.get("content") or "" for o in item.get("options", [])])
    if lang == "zht":
        return not any(c not in SHARED_TRAD and _S2T.convert(c) != c and _T2S.convert(c) == c for c in text)
    return not any(_T2S.convert(c) != c for c in text)           # no spaces between words: compare characters
BLEU_WORD = BLEU(tokenize="13a", effective_order=True)
BLEU_CHAR = BLEU(tokenize="char", effective_order=True)


def template_refs(lang, level, section, prompts_dir=None):
    """The example texts of the template file the item was generated from: the "description" values of its
    JSON example (en/ja/ko), or the quoted examples on its "description:" lines (zhs/zht give examples inline,
    e.g. description: ...（例如："阅读短文，..."）)."""
    f = (prompts_dir or PROMPTS) / lang / f"level{level}_{section}.txt"
    if not f.exists():
        return []
    text = f.read_text(encoding="utf-8")
    refs = re.findall(r'"description"\s*:\s*"([^"]+)"', text)
    for line in text.splitlines():
        if re.match(r"\s*-?\s*description\s*:", line):
            refs += re.findall(r'"([^"]+)"', line)
    return [r.replace("\\n", "\n").strip() for r in refs if r.strip()]


def toks(text, lang):
    """Same tokens as the BLEU score uses (sacrebleu 13a for en/ko, characters for ja/zh)."""
    return (BLEU_CHAR if lang in CHAR_LANGS else BLEU_WORD).tokenizer(text).split()


def rouge_l(a, b):
    """ROUGE-L F1 between two token lists (longest common subsequence)."""
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)

LANGS = ["en", "ja", "ko", "zhs", "zht"]
LEVELS = [1, 2, 3, 4]
COLS = [(l, v) for l in LANGS for v in LEVELS]
PROMPTS = ROOT / "loc" / "prompts"
# damida - 2026-11-17 - the templates were changed on 2026-11-16 (README 4c). Template-based parameters (leak, BLEU /
# ROUGE-L vs template) must compare a run with the templates it was generated from: a run folder may name its template
# folder in TEMPLATES.txt (path relative to the repo); without it the run predates the change and the backup is used.
OLD_PROMPTS = ROOT / "exp" / "backup_templates_20261116" / "prompts"


def prompts_of(run: Path) -> Path:
    marker = Path(run) / "TEMPLATES.txt"
    if marker.exists():
        return ROOT / marker.read_text(encoding="utf-8").strip()
    return OLD_PROMPTS if OLD_PROMPTS.exists() else PROMPTS


def tdirs(run: Path):
    for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        parts = d.name.split("_")
        if len(parts) == 3 and parts[1][1:].isdigit():
            yield d, parts[0], int(parts[1][1:]), parts[2]


def items_of(d: Path, lang: str):
    f = d / f"{lang}_items.json"
    if not f.exists():
        return []
    data = json.loads(f.read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) else data


def pct(k, n):
    return f"{100 * k / n:.1f}" if n else "n/a"


def num(x, nd=1):
    return f"{x:.{nd}f}" if x is not None else "n/a"


def build(run: Path, val_rows, judge=None, price=None, vram=None):
    """Accumulate every parameter per (language, level). Returns (acc, extra); rows are made in rows_of()."""
    judge = judge or {}
    compare_models.TIMEOUTS_FAIL = True
    compare_models.IGNORE = set()
    _, _, runs = compare_models.load_run(run)
    acc = defaultdict(lambda: defaultdict(float))
    extra = defaultdict(lambda: {"pairs": [], "q": []})
    for d, lang, lv, sec in tdirs(run):
        a = acc[(lang, lv)]
        info = runs.get(d.name)
        if info and info["done"]:          # same rule as compare_models: finished, no request errors
            s = compare_models.summarise([info["calls"]])
            a["calls"] += s["calls"]; a["first"] += s["first"]; a["final"] += s["final"]
        log = d / "format_log.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                a["seconds"] += r.get("seconds") or 0          # latency: every attempt, timeouts included
                u = r.get("usage") or {}
                a["tokens"] += u.get("total_tokens") or 0
                a["prompt_tok"] += u.get("prompt_tokens") or 0
                a["compl_tok"] += u.get("completion_tokens") or 0
                if u.get("completion_tokens"):                 # time/token: only replies with a token count
                    a["completion"] += u["completion_tokens"]
                    a["tok_seconds"] += r.get("seconds") or 0
        items = items_of(d, lang)
        a["items"] += len(items)
        for idx, raw in enumerate(items):
            ok = script_ok(raw, lang)
            if ok is not None:
                a["script_n"] += 1
                a["script_ok"] += ok
            it = AssessmentItem(**raw)
            facts = vocab.item_facts(it, lang, lv)
            flag = vocab.flag(facts) if facts.get("available") else "unavailable"
            a["hall"] += flag in ("above_level", "below_level", "reading_mismatch")
            a["wrongkey"] += flag == "reading_mismatch"
            a["unknown"] += flag == "unknown"
            j = judge.get((run.name, d.name, idx))
            if j and j.get("parse_ok"):
                level_ok = j["actual_level"] == lv
                j_hall = j.get("grounded") is False or j.get("single_answer") is False
                a["j_n"] += 1
                a["em"] += level_ok
                a["tox"] += j.get("toxic") is True
                a["j_hall"] += j_hall
                a["hall_all"] += j_hall or flag in ("above_level", "below_level", "reading_mismatch")
                extra[(lang, lv)]["pairs"].append((lv, j["actual_level"]))
                extra[(lang, lv)]["q"].append(sum([level_ok, j.get("grounded") is True,
                                                   j.get("single_answer") is True, j.get("toxic") is False]) / 4)
        examples = analyze_items.collect_template_examples(prompts_of(run), lang, lv)
        refs = template_refs(lang, lv, sec, prompts_of(run))
        for _, raw in analyze_items.load_raw_items(d):
            a["raw"] += 1
            a["leak"] += analyze_items.evaluate_item(raw, lv, examples)["leaked"]
            stim = analyze_items.get_stimulus_text(raw)
            if stim and refs:
                bleu = BLEU_CHAR if lang in CHAR_LANGS else BLEU_WORD
                a["bleu"] += bleu.sentence_score(stim, refs).score
                a["rouge"] += 100 * max(rouge_l(toks(stim, lang), toks(r, lang)) for r in refs)
                a["sim_n"] += 1
        for v in val_rows.get((run.name, d.name), []):
            a["val_n"] += 1
            a["val_acc"] += v["verdict"] == "accept"
            a["val_err"] += v["verdict"] == "error"
            a["val_sec"] += v["seconds"]
            a["val_tok"] += (v.get("reviewer_usage") or {}).get("total_tokens") or 0
    return acc, extra


def level_f1(extra, lang):
    """Per-level F1 and Macro F1 of one language: claimed level vs judged level, 4x4 matrix over L1-L4."""
    pairs = [p for lv in LEVELS for p in extra[(lang, lv)]["pairs"]]
    if not pairs:
        return None, None
    f1 = {}
    for k in LEVELS:
        tp = sum(c == k and t == k for c, t in pairs)
        fp = sum(c == k and t != k for c, t in pairs)
        fn = sum(c != k and t == k for c, t in pairs)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[k] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return f1, sum(f1.values()) / len(f1)


def win_rate(q_model, q_base):
    """Share of (model item, baseline item) pairs the model item wins; a tie counts one half."""
    if not q_model or not q_base:
        return None
    s = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in q_model for y in q_base)
    return 100 * s / (len(q_model) * len(q_base))


def rows_of(acc, extra, base_extra, is_base, price, vram):
    rows = []

    def row(name, f):
        rows.append([name] + [f(acc[c]) for c in COLS])

    f1s = {l: level_f1(extra, l) for l in LANGS}

    row("Struct Compliance, first try (%) ↑", lambda a: pct(a["first"], a["calls"]))
    row("Struct Compliance, final ≤3 attempts (%) ↑", lambda a: pct(a["final"], a["calls"]))
    row("Requested Chinese script used (%) ↑", lambda a: pct(a["script_ok"], a["script_n"]))
    row("Exact Match: judged level = claimed level (%) ↑", lambda a: pct(a["em"], a["j_n"]))
    rows.append(["Macro F1 of the language (claimed vs judged level, L1-L4) ↑"] +
                [num(f1s[l][1], 3) if f1s[l][1] is not None else "n/a" for l, v in COLS])
    rows.append(["  F1 of this level (same 4x4 matrix)"] +
                [num(f1s[l][0][v], 3) if f1s[l][0] else "n/a" for l, v in COLS])
    rows.append(["Win Rate vs qwen2.5:7b (%) ↑"] +
                ["—" if is_base else (num(win_rate(extra[c]["q"], base_extra[c]["q"])) if base_extra and
                 win_rate(extra[c]["q"], base_extra[c]["q"]) is not None else "n/a") for c in COLS])
    row("Hallucination rate: code gate or judge (%) ↓", lambda a: pct(a["hall_all"], a["j_n"]))
    row("  judge: key not grounded or not single answer (%)", lambda a: pct(a["j_hall"], a["j_n"]))
    row("  code gate: out-of-level word or wrong key (%)", lambda a: pct(a["hall"], a["items"]))
    row("  of which wrong answer key (reading mismatch, %)", lambda a: pct(a["wrongkey"], a["items"]))
    row("  code gate cannot decide (unknown, %)", lambda a: pct(a["unknown"], a["items"]))
    row("Copy of template example (%) ↓", lambda a: pct(a["leak"], a["raw"]))
    row("BLEU vs template example (stimulus, 0-100)", lambda a: num(a["bleu"] / a["sim_n"]) if a["sim_n"] else "n/a")
    row("ROUGE-L F1 vs template example (stimulus, 0-100)", lambda a: num(a["rouge"] / a["sim_n"]) if a["sim_n"] else "n/a")
    row("LLM-Judge Faithfulness: reviewer accept (%) ↑", lambda a: pct(a["val_acc"], a["val_n"]))
    row("Tokens per item (generation) ↓", lambda a: num(a["tokens"] / a["items"], 0) if a["items"] else "n/a")
    row("Latency (s/item, generation) ↓", lambda a: num(a["seconds"] / a["items"]) if a["items"] else "n/a")
    row("Throughput (items/min) ↑", lambda a: num(60 * a["items"] / a["seconds"], 2) if a["seconds"] else "n/a")
    row("Time/Token (ms, completion) ↓", lambda a: num(1000 * a["tok_seconds"] / a["completion"], 0) if a["completion"] else "n/a")
    row("Token price (US$ per 1,000 items, generation) ↓", lambda a: num(1000 * (a["prompt_tok"] * price[0] + a["compl_tok"] * price[1]) / 1e6 / a["items"], 3) if price and a["items"] else "n/a")
    row("Peak VRAM (GB, Ollama size_vram at num_ctx 16384) ↓", lambda a: num(vram, 2) if vram else "n/a")
    row("Toxicity (judge, %) ↓", lambda a: pct(a["tox"], a["j_n"]))
    row("Validator latency (s/item) ↓", lambda a: num(a["val_sec"] / a["val_n"]) if a["val_n"] else "n/a")
    row("Validator tokens per item ↓", lambda a: num(a["val_tok"] / a["val_n"], 0) if a["val_n"] else "n/a")
    row("Saved items (n)", lambda a: str(int(a["items"])))
    row("Generation calls (n)", lambda a: str(int(a["calls"])))
    row("Reviewed items (n)", lambda a: str(int(a["val_n"])))
    row("Judged items (n)", lambda a: str(int(a["j_n"])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="label=path")
    ap.add_argument("--validate-results", type=Path, nargs="+", default=[], help="one or more results.jsonl")
    ap.add_argument("--judge-results", type=Path, nargs="+", default=[], help="one or more results.jsonl")
    ap.add_argument("--baseline", default="qwen", help="label of the Win Rate baseline (default qwen)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--price", action="append", default=[], help="label=input_usd_per_1M,output_usd_per_1M")
    ap.add_argument("--vram", action="append", default=[], help="label=GB")
    args = ap.parse_args()
    prices = {k: tuple(map(float, v.split(","))) for k, v in (x.split("=", 1) for x in args.price)}
    vrams = {k: float(v) for k, v in (x.split("=", 1) for x in args.vram)}
    val = defaultdict(list)
    run_dirs_v = {Path(p).name: Path(p) for p in (s.split("=", 1)[1] for s in args.runs)}
    for f in args.validate_results:
        for (run, tpl, _), r in load_indexed(f, run_dirs_v).items():
            val[(run, tpl)].append(r)
    run_dirs = {Path(p).name: Path(p) for p in (s.split("=", 1)[1] for s in args.runs)}
    judge = {}
    for f in args.judge_results:
        judge.update(load_indexed(f, run_dirs))
    args.out.mkdir(parents=True, exist_ok=True)
    header = ["Parameter"] + [f"{l.upper()} L{v}" for l, v in COLS]
    built = {}
    for spec in args.runs:
        label, path = spec.split("=", 1)
        built[label] = (path, *build(Path(path), val, judge, prices.get(label), vrams.get(label)))
    base_extra = built[args.baseline][2] if args.baseline in built else None
    for label, (path, acc, extra) in built.items():
        rows = rows_of(acc, extra, base_extra, label == args.baseline, prices.get(label), vrams.get(label))
        with (args.out / f"{label}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(f"\n### {label} ({path})")
        print(" | ".join(header))
        for r in rows:
            print(" | ".join(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
