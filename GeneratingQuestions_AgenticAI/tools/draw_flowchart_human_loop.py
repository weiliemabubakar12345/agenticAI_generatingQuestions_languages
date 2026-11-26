# damida - 2026-11-20 - new: pipeline flowchart with the held-item queue and the expert check of a valid sample (planned part dashed)
"""
    ../.venv_lex/bin/python -W ignore -B tools/draw_flowchart_human_loop.py ../paper_draft/figures/pipeline_flow_human_loop.png ../paper_draft/figures/pipeline_flow_human_loop.pdf

Separate from tools/draw_flowchart.py: the paper's Figure (pipeline_flow.pdf) shows the pipeline as built and is NOT replaced.
This one adds the planned human step: held ("doubtful") items go to a review queue per language; a random sample of the bank
(12 per language, 3 per level, validator-passed items only) goes into a Google Form that a native
expert answers blind. Solid = built, dashed = planned. Duplicate check and audio are left out of this figure.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from draw_flowchart import BLUE, BLUE_BG, GREEN, GREEN_BG, GREY_BG, INK, MUTED, ORANGE, ORANGE_BG, arrow, box  # noqa: E402


def main(outs):
    fig, ax = plt.subplots(figsize=(6.85, 8.2))
    ax.set_xlim(-0.45, 10.45)
    ax.set_ylim(1.5, 15.8)
    ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    box(ax, 5.0, 15.2, 5.6, 0.8, "1. Request", "language, level L1-L4, section, number of items")
    arrow(ax, 5.0, 14.8, 5.0, 14.1)
    box(ax, 5.0, 13.6, 6.2, 0.95, "2. Generator agent", "fills the item template of its level; JSON-schema output\nopen 7-8B model, up to 3 attempts")
    arrow(ax, 5.0, 13.12, 5.0, 12.45)

    ax.add_patch(FancyBboxPatch((0.15, 10.5), 10.15, 1.95, boxstyle="round,pad=0.02,rounding_size=0.15",
                                linewidth=1.2, edgecolor=BLUE, facecolor=BLUE_BG))
    ax.text(5.22, 12.22, "3. Validator", ha="center", fontsize=8.4, fontweight="bold", color=BLUE)
    box(ax, 1.75, 11.25, 2.9, 1.0, "Rules + code gate", "no model; word lists\nreject or hold", edge=BLUE)
    box(ax, 5.0, 11.25, 2.9, 1.0, "LLM reviewer", "key hidden; guesses level\nblind (< claim: hold)", edge=BLUE)
    box(ax, 8.25, 11.25, 2.9, 1.0, "Blind solver", "answers without the key\nnot the key: hold", edge=BLUE)
    arrow(ax, 3.2, 11.25, 3.55, 11.25, color=BLUE)
    arrow(ax, 6.45, 11.25, 6.8, 11.25, color=BLUE)

    ax.add_patch(plt.Polygon([[3.5, 9.3], [5.0, 9.95], [6.5, 9.3], [5.0, 8.65]], closed=True,
                             facecolor=ORANGE_BG, edgecolor=ORANGE, linewidth=1.2))
    ax.text(5.0, 9.3, "4. Review gate", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    arrow(ax, 5.0, 10.5, 5.0, 9.97)

    # right column: held items -> human review -> accepted to the bank / rejected (same box as the validator's rejects)
    box(ax, 8.7, 9.3, 2.4, 1.0, "Review queue", "held (doubtful) items,\ngrouped by language", edge=ORANGE)
    arrow(ax, 6.5, 9.3, 7.5, 9.3, "held", color=ORANGE, ly=0.17)
    box(ax, 8.7, 7.0, 2.4, 1.0, "Human review", "native expert: accept,\nfix or reject (planned)", edge=ORANGE, dashed=True)
    arrow(ax, 8.7, 8.8, 8.7, 7.5, color=ORANGE, dashed=True)
    box(ax, 8.7, 5.0, 2.4, 0.75, "Rejected", "discarded and counted")
    arrow(ax, 8.7, 6.5, 8.7, 5.38, "reject", color=ORANGE, dashed=True, lx=0.4)
    # the validator's own rejects run down the far right edge into the same box
    ax.plot([10.25, 10.25], [10.5, 5.0], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(9.9, 5.0), xytext=(10.25, 5.0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.text(10.25, 8.0, "reject", fontsize=6.8, color=MUTED, ha="center", va="center", rotation=90,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    box(ax, 5.0, 7.0, 3.0, 0.8, "5. Item bank", "items that passed", edge=GREEN, face=GREEN_BG)
    arrow(ax, 5.0, 8.65, 5.0, 7.4, "passed", lx=0.4)
    arrow(ax, 7.5, 7.0, 6.5, 7.0, "accepted", color=ORANGE, dashed=True, ly=0.22)

    box(ax, 5.0, 5.0, 3.8, 0.9, "Bank sample", "12 per language, 3 per level\nvalidator-passed items only", dashed=True)
    # the sample is drawn from the validator-passed items BEFORE the human-accepted items join the bank
    ax.plot([5.0, 2.2, 2.2], [8.05, 8.05, 5.0], color=MUTED, lw=1.1, linestyle="--", solid_capstyle="butt")
    ax.annotate("", xy=(3.1, 5.0), xytext=(2.2, 5.0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, linestyle="--", shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.text(3.6, 8.25, "sample", fontsize=6.8, color=MUTED, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    box(ax, 5.0, 3.2, 5.0, 1.0, "Survey", "by native speakers / experts, per language\nblind to claimed level, key and judge", dashed=True)
    arrow(ax, 5.0, 4.55, 5.0, 3.7, dashed=True)
    ax.text(5.0, 2.0, "solid = built, dashed = planned; duplicate check and audio not shown", ha="center", fontsize=6.8, color=MUTED)
    for o in outs:
        fig.savefig(o, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:] or ["pipeline_flow_human_loop.png"])
