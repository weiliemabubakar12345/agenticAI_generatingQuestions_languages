# damida - 2026-11-21 - new: does the open reviewer's proofreading (tools/proofread_gemma.py) agree with the Claude language judge (tools/judge_language.py)?
"""
    ../.venv_genq/bin/python tools/proofread_eval.py        # writes exp/check/proofread_eval_v4.md

Per language: gemma "not OK" against the Sonnet language judge (taken as the reference, which is itself a model, not a native speaker): precision, recall,
and the effect of holding gemma-flagged items on the bank variants (size, valid share by the key-blind judge, language-OK share by the Sonnet judge).
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def idx(p):
    return {(r["run"], r["template"], r["idx"]): r for r in jl(p)}


def bad(j):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != j.get("level")


def wil(k, n):
    if not n:
        return 0.0, 0.0
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = p + z * z / 2 / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * (c - h) / d, 100 * (c + h) / d


def main():
    bank = {k: {tuple(x) for x in v} for k, v in json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text()).items()}
    J = idx(ROOT / "exp/judge/judge_sonnet55_blind_v4/results.jsonl")
    S = idx(ROOT / "exp/judge/language_sonnet55_v4/results.jsonl")
    G = idx(ROOT / "exp/validate/proofread_gemma3_12b_v4/results.jsonl")
    keys = [k for k in set().union(bank["v1"], bank["v2"], bank["v2+blind"]) if k in G and G[k].get("parse_ok") and k in S]
    L = lambda k: "zh" if k[1].startswith("zh") else k[1].split("_")[0]
    out = ["| Language | Items | Sonnet: faulty | gemma: faulty | both | gemma precision | gemma recall |", "|---|---|---|---|---|---|---|"]
    for lang in ("en", "ja", "ko", "zh", "all"):
        ks = [k for k in keys if lang == "all" or L(k) == lang]
        s = {k for k in ks if not S[k]["language_ok"]}
        g = {k for k in ks if not G[k]["language_ok"]}
        both = len(s & g)
        out.append(f"| {lang} | {len(ks)} | {len(s)} | {len(g)} | {both} | {100 * both / len(g):.0f}% | {100 * both / len(s):.0f}% |" if g and s else f"| {lang} | {len(ks)} | {len(s)} | {len(g)} | {both} | - | - |")
    out += ["", "Holding the items gemma calls faulty:", "", "| Bank | gemma hold | Bank size | Valid (key-blind) | Language OK (Sonnet) |", "|---|---|---|---|---|"]
    for name in ("v1", "v2", "v2+blind"):
        for lab, X in (("no", bank[name]), ("yes", {k for k in bank[name] if k in G and G[k].get("language_ok", True)})):
            n = len(X)
            v = sum(1 for k in X if k in J and not bad(J[k]))
            ok = sum(1 for k in X if S.get(k, {}).get("language_ok"))
            vl, vh = wil(v, n)
            ll, lh = wil(ok, n)
            out.append(f"| {name} | {lab} | {n} | {100 * v / n:.1f}% ({vl:.1f}-{vh:.1f}) | {100 * ok / n:.1f}% ({ll:.1f}-{lh:.1f}) |")
    (ROOT / "exp/check/proofread_eval_v4.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
