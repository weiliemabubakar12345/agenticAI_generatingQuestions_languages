# damida - 2026-11-30 - new: lexical profile of the Round 5 stimuli (same method and code as tools/lexical_profile.py, other runs)
"""
    ../.venv_lex/bin/python -B tools/v6_lexical.py      # -> exp/lexical_v6/profile.json, words.jsonl; prints the summary

Runs tools/lexical_profile.py unchanged except for the data: the six generators of the Round 5 paper (Qwen3.8-27B run v5 and the five
runs *_schema_v6), Round 5 pilot items left out, both Chinese scripts counted as Chinese (zh; one word list for both, Traditional text
converted to Simplified as in the original), "banked" = in the final bank (data_release/round4.jsonl and round5.jsonl, banked_final).
The fixed item-count assertion of the original (written for the Round 2 data) is not applied.
"""
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402

RUNS = [("Qwen3.8-27B", "qwen3.8_27b_schema_v5"), ("Gemma 4 31B", "gemma4_31b_schema_v6"), ("Muse Glimmer 30B", "muse_glimmer_30b_schema_v6"),
        ("Granite 4.2 8B", "granite4.2_8b_schema_v6"), ("DeepSeek V4.1 Flash", "deepseek_v4.1_flash_schema_v6"), ("Motif-3", "motif3_schema_v6")]

src = (ROOT / "tools/lexical_profile.py").read_text(encoding="utf-8")
src = src.replace("    assert n_items_check in", "    pass  # (Round 5) assert n_items_check in")
LP = types.ModuleType("lexical_profile_v6")
LP.__file__ = str(ROOT / "tools/lexical_profile.py")
exec(compile(src, "lexical_profile.py", "exec"), LP.__dict__)
LP.OUT = ROOT / "exp" / "lexical_v6"


def collect():
    rel = {}
    for f in ("data_release/round4.jsonl", "data_release/round5.jsonl"):
        for line in (ROOT / f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rel[(r["run"], r["template"], r["idx"])] = r
    rows = []
    for model, run in RUNS:
        rd = ROOT / "exp/fmt" / run
        for d in sorted(p for p in rd.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, sec = d.name.split("_")
            texts = {}
            for idx, it in enumerate(items_of(rd, d.name, lang)):
                r = rel[(run, d.name, idx)]
                if r.get("in_estimates") is False:
                    continue
                full = " ".join([it["text"], it.get("question") or ""] + [o["content"] for o in it["options"]])
                t = texts.setdefault(it["text"].strip(), {"banked": False, "full": []})
                t["banked"] |= bool(r.get("banked_final"))
                t["full"].append(full)
            L = "zh" if lang.startswith("zh") else lang
            for text, t in texts.items():
                rows.append({"model": model, "template": d.name, "lang": L, "level": int(lv[1:]), "section": sec,
                             "text": text, "banked": t["banked"], "full": t["full"]})
    return rows


LP.collect = collect
if __name__ == "__main__":
    sys.exit(LP.main())
