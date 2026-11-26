# damida - 2026-11-11 - new: figures and summary numbers for the paper draft (radar chart + overall table)
"""
    python tools/paper_figures.py --out ../paper_draft/figures

Overall numbers per model are pooled over all 40 templates (item- or call-weighted, not an average of cells), from the
same data and code as tools/param_table.py. Radar axes, all 0-100, higher = better:
  Struct compliance   share of generation calls that follow the template within 3 attempts
  Level match         judge: judged level = claimed level (Exact Match)
  Reviewer accept     LLM reviewer accepts the item (Faithfulness)
  No hallucination    100 - share of items the code gate or the judge flags (wrong/ungrounded key, >1 answer,
                      out-of-level word)
  Token efficiency    100 x (fewest generation tokens per item among the models) / (this model's tokens per item)
Speed is left out on purpose: the server slowed down during the runs, so wall time is not comparable across models.
Palette: the validated reference categorical palette, slots 1-4 in fixed order.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import param_table as P  # noqa: E402
from result_index import load_indexed  # noqa: E402

from evalsrc import RUNS  # noqa: E402
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
AXES = ["Struct\ncompliance", "Level match\n(judge)", "Reviewer\naccept", "No\nhallucination", "Token\nefficiency"]


def overall():
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    val = {}
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET)
    for (run, tpl, _), r in load_indexed(ROOT / evalsrc.VAL[0], dirs).items():
        val.setdefault((run, tpl), []).append(r)
    judge = load_indexed(ROOT / evalsrc.JUDGE[0], dirs)
    out = {}
    for name, p in RUNS:
        acc, _ = P.build(ROOT / p, val, judge)
        s = {k: sum(a[k] for a in acc.values()) for k in
             ("final", "calls", "first", "em", "j_n", "val_acc", "val_n", "hall_all", "tokens", "items")}
        out[name] = {"struct_first": 100 * s["first"] / s["calls"], "struct": 100 * s["final"] / s["calls"],
                     "level_match": 100 * s["em"] / s["j_n"], "accept": 100 * s["val_acc"] / s["val_n"],
                     "no_halluc": 100 - 100 * s["hall_all"] / s["j_n"], "tokens_per_item": s["tokens"] / s["items"],
                     "items": int(s["items"]), "calls": int(s["calls"])}
    best = min(v["tokens_per_item"] for v in out.values())
    for v in out.values():
        v["token_eff"] = 100 * best / v["tokens_per_item"]
    return out


def radar(stats, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    keys = ["struct", "level_match", "accept", "no_halluc", "token_eff"]
    ang = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    ang += ang[:1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.6, 5.4), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#6b6b66", fontsize=7)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(AXES, color="#2b2b28")
    ax.tick_params(axis="x", pad=16)
    ax.grid(color="#d9d8d2", linewidth=0.6)
    ax.spines["polar"].set_color("#bdbcb5")
    for (name, v), c in zip(stats.items(), COLORS):
        vals = [v[k] for k in keys] + [v[keys[0]]]
        ax.plot(ang, vals, color=c, linewidth=2, label=name)
        ax.fill(ang, vals, color=c, alpha=0.08)
        ax.scatter(ang[:-1], vals[:-1], s=22, color=c, edgecolor="white", linewidth=1, zorder=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    fig.text(0.5, 0.005, "All axes 0-100, further from the centre is better. Pooled over 5 languages x 4 levels.",
             ha="center", fontsize=7, color="#6b6b66")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "radar_models.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "radar_models.png", dpi=220, bbox_inches="tight")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    stats = overall()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overall_by_model.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for k, v in stats.items():
        print(k, {a: round(b, 1) for a, b in v.items()})
    radar(stats, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
