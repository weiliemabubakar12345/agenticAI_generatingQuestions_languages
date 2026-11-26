# damida - 2026-11-18 - new: assemble the final run ("v3") of the paper from round 2 (en, ja, ko) and round 2b (zhs, zht without the
# vocabulary hint): run folders, and the reviewer / judge / solver result files with the run name renamed to *_v3.
"""
    ../.venv_genq/bin/python tools/make_round3.py
The vocabulary hint exists for Chinese only, so English, Japanese and Korean of round 2 are the same pipeline as in round 3; their
items and verdicts are reused, not generated or judged again. Round 2 (Chinese with the hint) stays as *_v2 for the hint comparison.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]
NONZH = ("en_", "ja_", "ko_")


def copy_run(src: Path, dst: Path, keep):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if ".aborted" in p.name or not keep(p.name):
            continue
        t = dst / p.name
        if p.is_dir():
            if t.exists():
                shutil.rmtree(t)
            shutil.copytree(p, t)
        else:
            shutil.copy2(p, t)


def read(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def merge(out: Path, parts):
    """parts: [(results.jsonl, filter(record) -> bool, {old run: new run})]"""
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for path, ok, rename in parts:
            for r in read(path):
                if r["run"] in rename and ok(r):
                    r["run"] = rename[r["run"]]
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n += 1
    print(f"{n:5d} records -> {out.relative_to(ROOT)}")


def main():
    fmt = ROOT / "exp/fmt"
    for m in MODELS:
        v2, nh, v3 = fmt / f"{m}_schema_v2", fmt / f"{m}_schema_v2nh", fmt / f"{m}_schema_v3"
        copy_run(v2, v3, lambda n: n.startswith(NONZH) or n == "TEMPLATES.txt")
        copy_run(nh, v3, lambda n: n.startswith(("zhs_", "zht_")))
        copy_run(fmt / f"{m}_schema_v2nh_zht_from_zhs", fmt / f"{m}_schema_v3_zht_from_zhs", lambda n: True)
        for d in (v3, fmt / f"{m}_schema_v3_zht_from_zhs"):
            (d / "TEMPLATES.txt").write_text("loc/prompts", encoding="utf-8")
        print(m, len([p for p in v3.iterdir() if p.is_dir()]), "template folders")
    main_names = {f"{m}_schema_v2": f"{m}_schema_v3" for m in MODELS}
    nh_names = {f"{m}_schema_v2nh": f"{m}_schema_v3" for m in MODELS}
    conv_names = {f"{m}_schema_v2nh_zht_from_zhs": f"{m}_schema_v3_zht_from_zhs" for m in MODELS}
    is_nonzh = lambda r: r["template"].startswith(NONZH)       # noqa: E731
    always = lambda r: True                                    # noqa: E731
    V, J, C = ROOT / "exp/validate", ROOT / "exp/judge", ROOT / "exp/check"
    merge(V / "reviewer_gemma3_12b_item_v3/results.jsonl",
          [(V / "reviewer_gemma3_12b_item_v2/results.jsonl", is_nonzh, main_names),
           (V / "reviewer_gemma3_12b_item_v2nh/results.jsonl", always, nh_names)])
    merge(V / "reviewer_gemma3_12b_item_v3_zhtconv/results.jsonl",
          [(V / "reviewer_gemma3_12b_item_v2nh_zhtconv/results.jsonl", always, conv_names)])
    merge(J / "judge_sonnet55_blind_v3/results.jsonl",
          [(J / "judge_sonnet55_blind_v2/results.jsonl", is_nonzh, main_names),
           (J / "judge_sonnet55_blind_v2nh/results.jsonl", always, {**nh_names, **conv_names})])
    merge(C / "solver_haiku_v3/results.jsonl",
          [(C / "solver_haiku_v2/results.jsonl", is_nonzh, main_names),
           (C / "solver_haiku_v2nh/results.jsonl", always, nh_names)])


main()
