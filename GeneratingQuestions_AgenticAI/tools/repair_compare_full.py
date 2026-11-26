# damida - 2026-11-19 - new: all item-level parameters of tools/param_table.py for the bank before and after the repair loop
import json, re, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import repair_eval as E
import param_table as P
import analyze_items
from result_index import items_of, load_indexed
from schemas.items_schemas import AssessmentItem
from validator import vocab

pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
base_dirs = {f"{m}_schema_v3": ROOT / "exp/fmt" / f"{m}_schema_v3" for m in E.MODELS}
rev = load_indexed(E.BASE_REV, base_dirs)
chk = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.BASE_CHK)}
jb = load_indexed(E.BASE_JUDGE, base_dirs)
sv = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.SOLVER_OUT / "results.jsonl")}
jd = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.JUDGE_OUT / "results.jsonl")}
PROMPTS = ROOT / "loc/prompts"


def collect(entries):
    """entries: [(raw, lang, lv, sec, judge)] -> parameter dict (same definitions as param_table.build / rows_of)"""
    a = defaultdict(float)
    pairs = defaultdict(list)
    for raw, lang, lv, sec, j in entries:
        a["items"] += 1
        ok = P.script_ok(raw, lang)
        if ok is not None:
            a["script_n"] += 1; a["script_ok"] += ok
        facts = vocab.item_facts(AssessmentItem(**raw), lang, lv)
        flag = vocab.flag(facts) if facts.get("available") else "unavailable"
        gate = flag in ("above_level", "below_level", "reading_mismatch")
        a["gate"] += gate; a["wrongkey"] += flag == "reading_mismatch"; a["unknown"] += flag == "unknown"
        jh = j.get("grounded") is False or j.get("single_answer") is False
        a["j_hall"] += jh; a["hall_all"] += jh or gate
        a["em"] += j["actual_level"] == lv; a["tox"] += j.get("toxic") is True
        a["valid"] += not E.bad(j, lv)
        pairs[lang].append((lv, j["actual_level"]))
        ex = {re.sub(r"\W+", "", e).lower() for e in analyze_items.collect_template_examples(PROMPTS, lang, lv)}
        vals = [raw["text"]] + [o["content"] for o in raw["options"]]
        a["leak"] += any(re.sub(r"\W+", "", v).lower() in ex for v in vals if re.sub(r"\W+", "", v))
        stim = raw["text"]
        refs = P.template_refs(lang, lv, sec, PROMPTS)
        if stim and refs:
            bleu = P.BLEU_CHAR if lang in P.CHAR_LANGS else P.BLEU_WORD
            a["bleu"] += bleu.sentence_score(stim, refs).score
            a["rouge"] += 100 * max(P.rouge_l(P.toks(stim, lang), P.toks(r, lang)) for r in refs)
            a["sim_n"] += 1
    f1 = []
    for lang, pr in pairs.items():
        per = []
        for k in (1, 2, 3, 4):
            tp = sum(c == k and t == k for c, t in pr); fp = sum(c == k and t != k for c, t in pr); fn = sum(c != k and t == k for c, t in pr)
            p_ = tp / (tp + fp) if tp + fp else 0.0; r_ = tp / (tp + fn) if tp + fn else 0.0
            per.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        f1.append(sum(per) / 4)
    n = a["items"]
    return {"Bank items (n)": n, "Valid items (%)": 100 * a["valid"] / n,
            "Hallucination rate: code gate or judge (%)": 100 * a["hall_all"] / n,
            "  judge: key not grounded / not one answer (%)": 100 * a["j_hall"] / n,
            "  code gate: out-of-level word or wrong key (%)": 100 * a["gate"] / n,
            "  of which wrong reading key (%)": 100 * a["wrongkey"] / n,
            "  code gate cannot decide (%)": 100 * a["unknown"] / n,
            "Exact match: judged level = claimed (%)": 100 * a["em"] / n,
            "Macro F1 (mean over the 4 languages)": sum(f1) / len(f1),
            "Chinese script used (%)": 100 * a["script_ok"] / a["script_n"] if a["script_n"] else float("nan"),
            "Copy of a template example, verbatim (%)": 100 * a["leak"] / n,
            "BLEU vs template example": a["bleu"] / a["sim_n"], "ROUGE-L vs template example": a["rouge"] / a["sim_n"],
            "Reviewer accept (%)": 100.0, "Toxicity (%)": 100 * a["tox"] / n}


def entries_for(m, arm):
    run = f"{m}_schema_v3"
    skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(run))
    before, after = [], []
    for t in sorted(p.name for p in (ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
        lang, lv, sec = t.split("_")
        if lang == skip:
            continue
        its = items_of(ROOT / "exp/fmt" / run, t, lang)
        for i, raw in enumerate(its):
            k = (run, t, i)
            if chk[k]["final"] == "ok" and rev[k]["verdict"] == "accept" and not rev[k].get("needs_review"):
                before.append((raw, lang, int(lv[1:]), sec, jb[k]))
    after = list(before)
    cname = f"{m}_schema_v3_{arm}"
    cm = json.loads((E.CAND / cname / "cand_map.json").read_text())
    for t, lst in cm.items():
        lang, lv, sec = t.split("_")
        its = items_of(E.CAND / cname, t, lang)
        for pos in range(len(lst)):
            s = sv.get((cname, t, pos)); j = jd.get((cname, t, pos))
            if s and s.get("final") == "ok" and j and j.get("parse_ok"):
                after.append((its[pos], lang, int(lv[1:]), sec, j))
    return before, after


out = {}
for arm in E.ARMS:
    allb, alla = [], []
    for m in E.MODELS:
        b, a = entries_for(m, arm)
        out[(arm, E.LABEL[m])] = (collect(b), collect(a))
        allb += b; alla += a
    out[(arm, "All models")] = (collect(allb), collect(alla))
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(ROOT / "exp/repair/compare_full.json", "w"), indent=1)
for arm in E.ARMS:
    names = [E.LABEL[m] for m in E.MODELS] + ["All models"]
    print(f"\n### arm {arm}: bank before -> after the repair loop\n")
    print("| Parameter | " + " | ".join(names) + " |"); print("|---|" + "---|" * len(names))
    for key in out[(arm, names[0])][0]:
        cells = []
        for nme in names:
            b, a = out[(arm, nme)]
            f = (lambda x: f"{x:.0f}") if key.endswith("(n)") else ((lambda x: f"{x:.3f}") if "F1" in key else (lambda x: f"{x:.1f}"))
            cells.append(f"{f(b[key])} -> {f(a[key])}")
        print(f"| {key} | " + " | ".join(cells) + " |")
