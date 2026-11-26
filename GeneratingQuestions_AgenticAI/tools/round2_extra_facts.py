# damida - 2026-11-25 - new: Round-2 facts for the paper that no table gives (yield, valid items not banked, template-copy
# sensitivity, key-stimulus lexical overlap). Reads data_release/round2.jsonl. Run: ../.venv_genq/bin/python -I tools/round2_extra_facts.py "$PWD"
import json, re, sys, collections, random
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "tools"))
import analyze_items  # noqa: E402

TPL = ROOT / "data_release/templates/revised_rounds2-3"
rows = [json.loads(l) for l in (ROOT / "data_release/round2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [r for r in rows if r["in_main_results"]]
print("items", len(rows))

ex_cache = {}
def examples(lang, level):
    k = (lang, level)
    if k not in ex_cache:
        ex_cache[k] = analyze_items.collect_template_examples(TPL, lang, level)
    return ex_cache[k]

def outcome(r):
    rev = r["reviewer"]
    if rev["verdict"] == "reject":
        return "discard_reviewer"
    if rev.get("needs_review"):
        return "held_gate"
    if r["rules"] == "reject":
        return "discard_rules"
    if r["rules"] == "hold":
        return "held_rules"
    if (r.get("solver") or {}).get("verdict") != "pass":
        return "held_solver"
    return "banked"

c = collections.Counter()
per_model = collections.defaultdict(collections.Counter)
for r in rows:
    o = outcome(r)
    assert (o == "banked") == bool(r["banked_main"]), (o, r["banked_main"])
    v = bool(r["valid"])
    stim = (r["item"]["text"] or "").strip()
    copied = bool(stim) and stim in examples(r["lang"], r["level"])
    r["_copied"] = copied
    for cc in (c, per_model[r["model"]]):
        cc["n"] += 1; cc["valid"] += v; cc[o] += 1; cc[o + "_valid"] += v
        cc["copied"] += copied; cc["copied_valid"] += copied and v
        if o == "banked":
            cc["bank_copied"] += copied; cc["bank_copied_valid"] += copied and v
print(dict(c))
n = c["n"]; bank = c["banked"]; vb = c["banked_valid"]; vall = c["valid"]
held = c["held_gate"] + c["held_rules"] + c["held_solver"]
held_v = c["held_gate_valid"] + c["held_rules_valid"] + c["held_solver_valid"]
disc_v = c["discard_reviewer_valid"] + c["discard_rules_valid"]
print(f"valid before {vall} ({100*vall/n:.1f}%), bank {bank} valid {vb} ({100*vb/bank:.1f}%)")
print(f"yield per 10 written: no filter {10*vall/n:.2f}, full {10*vb/n:.2f}")
print(f"valid not banked {vall-vb} ({100*(vall-vb)/vall:.1f}% of valid): held {held_v} of {held} held, discarded {disc_v}")
for k in ("held_gate", "held_rules", "held_solver", "discard_reviewer", "discard_rules"):
    print(f"  {k}: {c[k]} items, {c[k+'_valid']} valid")
print(f"copied stimulus: all {c['copied']} ({100*c['copied']/n:.1f}%), valid among copied {c['copied_valid']}; "
      f"bank copied {c['bank_copied']} ({100*c['bank_copied']/bank:.1f}% of bank), valid {c['bank_copied_valid']}")
nb2 = bank - c["bank_copied"]; vb2 = vb - c["bank_copied_valid"]
n2 = n - c["copied"]; v2 = vall - c["copied_valid"]
print(f"without copied: valid before {100*v2/n2:.1f}% (n={n2}), in bank {100*vb2/nb2:.1f}% (n={nb2}), gain {100*vb2/nb2-100*v2/n2:.1f}")
for m, cc in per_model.items():
    print(f"  {m}: n {cc['n']} bank {cc['banked']} valid-bank {cc['banked_valid']} yield {10*cc['banked_valid']/cc['n']:.2f} "
          f"nofilter yield {10*cc['valid']/cc['n']:.2f} bank copied {cc['bank_copied']}")

# ---- key-stimulus lexical overlap ----
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
def units(s, lang):
    s = s.lower()
    if lang == "en":
        return {w for w in re.findall(r"[a-z']+", s) if len(w) >= 3}
    s = re.sub(r"\s+", "", s)
    s = "".join(ch for ch in s if CJK.match(ch) or ch.isalnum())
    return {s[i:i+2] for i in range(len(s) - 1)}

def overlap(opt, stim, lang):
    u = units(opt, lang)
    if not u:
        return None
    return len(u & units(stim, lang)) / len(u)

oc = collections.Counter(); bylv = collections.defaultdict(collections.Counter)
rng = random.Random(0)
for r in rows:
    it = r["item"]; stim = it["text"] or ""
    if len(re.sub(r"\s+", "", stim)) < 40:   # word- and sentence-level items: overlap is by design
        continue
    opts = {o["key"]: o["content"] for o in it["options"]}
    if it["correct_answer"] not in opts:
        continue
    ov = {k: overlap(v, stim, r["lang"]) for k, v in opts.items()}
    if any(x is None for x in ov.values()):
        continue
    best = max(ov.values())
    tops = [k for k, x in ov.items() if x == best]
    key_top = it["correct_answer"] in tops
    unique_top = key_top and len(tops) == 1
    verb_key = re.sub(r"\s+", "", opts[it["correct_answer"]].lower()) in re.sub(r"\s+", "", stim.lower())
    verb_dis = [k for k in opts if k != it["correct_answer"] and re.sub(r"\s+", "", opts[k].lower()) in re.sub(r"\s+", "", stim.lower())]
    keyonly = verb_key and not verb_dis
    grp = ["all"] + (["bank"] if r["banked_main"] else []) + (["valid"] if r["valid"] else [])
    for g in grp:
        oc[g + "_n"] += 1; oc[g + "_top"] += unique_top; oc[g + "_keyonly"] += keyonly
        oc[g + "_keyov"] += ov[it["correct_answer"]]
        oc[g + "_disov"] += sum(v for k, v in ov.items() if k != it["correct_answer"]) / 3
    bylv[(r["lang"][:2], r["level"])]["n"] += 1; bylv[(r["lang"][:2], r["level"])]["top"] += unique_top
for g in ("all", "bank", "valid"):
    k = oc[g + "_n"]
    print(f"overlap {g}: n {k}, key uniquely highest overlap {100*oc[g+'_top']/k:.1f}% (chance <=25%), key verbatim and no distractor verbatim "
          f"{100*oc[g+'_keyonly']/k:.1f}%, mean overlap key {oc[g+'_keyov']/k:.2f} vs distractors {oc[g+'_disov']/k:.2f}")
for k in sorted(bylv):
    print("  ", k, bylv[k]["n"], f"{100*bylv[k]['top']/bylv[k]['n']:.0f}%")
