# damida - 2026-11-30 - new: Figure 1 of the Round 5 paper (copy of draw_flowchart_main.py): generators of Round 5, language gate in the validator,
# no blind level guess (not used), native-speaker check drawn from all written items (Survey 4)
"""
    ../.venv_genq/bin/python -W ignore -B tools/draw_flowchart_main.py ../paper_draft/figures/pipeline_flow.png ../paper_draft/figures/pipeline_flow.pdf

Matches Algorithm 1 of the paper (agents/validated_agent.py): rule checks -> code gate -> key-blind reviewer -> [blind level guess, revised validator
only] -> solver -> review gate -> duplicate check -> audio -> bank. Solid = built and used for the main results; dashed blue = revised validator (tested
on a third run); dashed orange / grey = planned human steps, not yet carried out. The older figure (as built, 2026-11-17) is tools/draw_flowchart.py.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from draw_flowchart import BLUE, BLUE_BG, GREEN, GREEN_BG, INK, MUTED, ORANGE, ORANGE_BG, arrow, box  # noqa: E402


def main(outs):
    fig, ax = plt.subplots(figsize=(6.85, 11.3))
    ax.set_xlim(-0.45, 10.45)
    ax.set_ylim(-1.3, 17.8)
    ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    box(ax, 5.0, 17.25, 5.6, 0.7, "1. Request", "language, level L1-L4, section, number of items")
    arrow(ax, 5.0, 16.9, 5.0, 16.38)
    box(ax, 5.0, 15.9, 6.4, 0.95, "2. Generator agent", "fills the item template of its level; JSON-schema output\nopen model (8.8B dense to 552B MoE), up to 3 attempts")
    arrow(ax, 5.0, 15.42, 5.0, 14.92)

    ax.add_patch(FancyBboxPatch((0.15, 11.55), 10.15, 3.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                                linewidth=1.2, edgecolor=BLUE, facecolor=BLUE_BG))
    ax.text(5.22, 14.65, "3. Validator", ha="center", fontsize=8.4, fontweight="bold", color=BLUE)
    box(ax, 1.75, 13.75, 2.9, 0.95, "Rule checks", "no model (Table 2)\nreject or hold", edge=BLUE)
    box(ax, 5.0, 13.75, 2.9, 0.95, "Code gate", "word lists: ok, above,\nbelow, wrong reading", edge=BLUE)
    box(ax, 8.25, 13.75, 2.9, 0.95, "LLM reviewer", "key hidden; solves the item\naccept / reject + reason", edge=BLUE)
    arrow(ax, 3.2, 13.75, 3.55, 13.75, color=BLUE)
    arrow(ax, 6.45, 13.75, 6.8, 13.75, color=BLUE)
    box(ax, 5.0, 12.3, 2.9, 0.9, "Blind solver", "answers without the key\nnot the key: hold", edge=BLUE)
    box(ax, 8.25, 12.3, 2.9, 0.9, "Language gate", "rules + LLM language check\nfault: hold", edge=BLUE)
    arrow(ax, 7.3, 13.27, 6.3, 12.76, color=BLUE)                    # reviewer -> solver (validator of the main results)
    arrow(ax, 6.45, 12.3, 6.8, 12.3, color=BLUE)                     # solver -> language gate

    ax.add_patch(plt.Polygon([[3.5, 10.35], [5.0, 10.9], [6.5, 10.35], [5.0, 9.8]], closed=True,
                             facecolor=ORANGE_BG, edgecolor=ORANGE, linewidth=1.2))
    ax.text(5.0, 10.35, "4. Review gate", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    arrow(ax, 5.0, 11.55, 5.0, 10.92)
    box(ax, 5.0, 8.9, 3.0, 0.65, "5. Duplicate check", "text, question and options")
    arrow(ax, 5.0, 9.8, 5.0, 9.23, "passed", lx=0.42)
    # damida 2026-11-26: listening/reading and bank-sample boxes 0.95 high (second body line no longer on the border)
    # damida 2026-11-23: after the duplicate check the items split by section (listening -> audio, reading -> straight on); one bank file per language
    arrow(ax, 5.0, 8.57, 5.0, 8.32)
    ax.add_patch(plt.Polygon([[4.0, 7.85], [5.0, 8.3], [6.0, 7.85], [5.0, 7.4]], closed=True,
                             facecolor="white", edgecolor=MUTED, linewidth=1.2))
    ax.text(5.0, 7.85, "6. Section", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
    box(ax, 2.9, 6.8, 3.0, 0.95, "Listening items", "text-to-speech audio;\noff in the experiments")
    box(ax, 6.75, 6.8, 2.3, 0.95, "Reading items", "no audio")
    ax.plot([4.0, 2.9], [7.85, 7.85], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(2.9, 7.28), xytext=(2.9, 7.85),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.plot([6.0, 6.75], [7.85, 7.85], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(6.75, 7.28), xytext=(6.75, 7.85),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=2, mutation_scale=10))
    box(ax, 5.0, 5.4, 3.7, 0.95, "7. Item bank", "items that passed\none JSON file per language", edge=GREEN, face=GREEN_BG)
    ax.plot([2.9, 2.9, 7.0 - 0.25], [6.32, 6.08, 6.08], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.plot([6.75, 6.75], [6.32, 6.08], color=MUTED, lw=1.1, solid_capstyle="butt")
    arrow(ax, 5.0, 6.08, 5.0, 5.82)

    box(ax, 8.7, 10.35, 2.4, 0.9, "Review queue", "held (doubtful) items,\ngrouped by language", edge=ORANGE)
    arrow(ax, 6.5, 10.35, 7.5, 10.35, "held", color=ORANGE, ly=0.17)
    box(ax, 8.7, 5.4, 2.4, 0.9, "Human review", "native expert: accept,\nfix or reject (planned)", edge=ORANGE, dashed=True)
    arrow(ax, 8.7, 9.9, 8.7, 5.87, color=ORANGE, dashed=True)
    arrow(ax, 7.5, 5.4, 6.85, 5.4, "accepted", color=ORANGE, dashed=True, ly=0.32)
    box(ax, 8.7, 3.7, 2.4, 0.7, "Rejected", "discarded and counted")
    arrow(ax, 8.7, 4.92, 8.7, 4.05, "reject", color=ORANGE, dashed=True, lx=0.4)
    ax.plot([10.25, 10.25], [11.55, 3.7], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(9.9, 3.7), xytext=(10.25, 3.7),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.text(10.25, 10.6, "reject", fontsize=6.8, color=MUTED, ha="center", va="center", rotation=90,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    # damida 2026-12-02: an item whose fingerprint is already in the bank is discarded too (Algorithm 1), not just passed on
    ax.plot([6.5, 10.25], [8.9, 8.9], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.text(7.55, 8.9, "duplicate", fontsize=6.8, color=MUTED, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    # sample of all written items (banked or not), taken from the generator output
    ax.plot([1.8, -0.2, -0.2], [15.9, 15.9, 4.0], color=MUTED, lw=1.1, linestyle="--", solid_capstyle="butt")
    ax.annotate("", xy=(2.08, 4.0), xytext=(-0.2, 4.0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, linestyle="--", shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.text(-0.2, 9.0, "sample", fontsize=6.8, color=MUTED, ha="center", va="center", rotation=90,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    box(ax, 4.2, 4.0, 4.2, 0.95, "Written-item sample", "16 per language set (banked or not);\nthe follow-up adds reference items", dashed=True)
    box(ax, 4.2, 2.55, 5.2, 0.9, "Surveys (two)", "three native speakers per language set; blind to\nmodel, level, key, validator and judge", dashed=True)
    arrow(ax, 4.2, 3.52, 4.2, 3.02, dashed=True)
    ax.text(5.0, -0.95, "solid = used in this study; dashed = evaluation and human steps\n"
                       "(surveys carried out; review queue not worked)",
            ha="center", va="center", fontsize=6.8, color=MUTED, linespacing=1.4)
    for o in outs:
        fig.savefig(o, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:] or ["pipeline_flow_main.png"])
