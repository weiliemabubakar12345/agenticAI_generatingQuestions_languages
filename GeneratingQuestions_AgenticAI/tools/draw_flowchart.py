# damida - 2026-11-12 - edit: cleaner layout (supervisor)
# damida - 2026-11-11 - new: pipeline flowchart as built (replaces the October docs/pipeline_flow.jpg)
"""
    python tools/draw_flowchart.py docs/pipeline_flow.png ../paper_draft/figures/pipeline_flow.pdf

Order of the steps follows the code: GeneratorAgent / ValidatedGeneratorAgent (agents/validated_agent.py):
generate (template request with JSON schema, contract check, up to 3 attempts) -> convert the reply to bank items
-> validator (rule checks, code gate, key-blind LLM reviewer, blind solver) -> reject / review gate -> duplicate check -> audio -> bank.
Solid = built, dashed = planned. Blue = validator, orange = human review.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, MUTED, GRID = "#2b2b28", "#6b6b66", "#bdbcb5"
BLUE, BLUE_BG = "#2a78d6", "#eaf2fc"
ORANGE, ORANGE_BG = "#d95926", "#fdeee6"
GREEN, GREEN_BG = "#008300", "#e8f4e8"
GREY_BG = "#f4f3ef"


def box(ax, x, y, w, h, title, body="", edge=GRID, face="white", dashed=False, lw=1.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=lw, edgecolor=edge, facecolor=face, linestyle="--" if dashed else "-"))
    if not body:
        ax.text(x, y, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
        return
    top = y + h / 2
    ax.text(x, top - 0.2, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    ax.text(x, top - 0.38, body, ha="center", va="top", fontsize=7.0, color=INK, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, label="", color=MUTED, dashed=False, lx=0.0, ly=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, linestyle="--" if dashed else "-",
                                shrinkA=2, shrinkB=2, mutation_scale=10))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=6.8, color=color, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def main(outs):
    # damida 2026-11-12: cleaner layout on request (one spine, no file paths, no in-figure title/footer, no planned box)
    fig, ax = plt.subplots(figsize=(6.85, 9.0))
    ax.set_xlim(-0.45, 10.45)
    ax.set_ylim(1.7, 15.85)
    ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    box(ax, 5.0, 15.15, 4.6, 0.85, "1. Request", "language (EN, JA, KO, ZH),\nlevel L1-L4, section, number of items")
    arrow(ax, 5.0, 14.72, 5.0, 13.88)
    box(ax, 5.0, 13.2, 4.8, 1.3, "2. Generator agent (one per level)",
        "fills the item template; JSON-schema output\ntemplate check, up to 3 attempts\n"
        "reply -> items: stimulus, question, options, key")
    box(ax, 0.85, 13.2, 2.2, 0.85, "Item templates", "40 templates\n(5 x 4 x 2)", face=GREY_BG)
    box(ax, 9.15, 13.2, 2.2, 0.85, "Generator LLM", "open 7-8B model", face=GREY_BG)
    arrow(ax, 1.95, 13.2, 2.6, 13.2)
    arrow(ax, 8.05, 13.2, 7.4, 13.2)
    arrow(ax, 5.0, 12.55, 5.0, 11.72)

    # damida 2026-11-17: validator with four checks (rule checks, code gate, key-blind reviewer, blind solver)
    ax.add_patch(FancyBboxPatch((0.15, 8.85), 10.15, 2.85, boxstyle="round,pad=0.02,rounding_size=0.15",
                                linewidth=1.2, edgecolor=BLUE, facecolor=BLUE_BG))
    ax.text(5.22, 11.45, "3. Validator (four checks)", ha="center", fontsize=8.4, fontweight="bold", color=BLUE)
    box(ax, 1.75, 10.45, 2.9, 1.05, "Rule checks", "no model: cut-off text,\nmissing blank, wrong script\nreject or hold", edge=BLUE)
    box(ax, 5.0, 10.45, 2.9, 1.05, "Code gate", "word level vs. level band\nok / above / below /\nwrong reading / unknown",
        edge=BLUE)
    box(ax, 8.25, 10.45, 2.9, 1.05, "LLM reviewer", "key hidden, solves the item\ncode-gate facts as context\naccept / reject + reason",
        edge=BLUE)
    box(ax, 5.0, 9.35, 2.9, 0.7, "Word lists", "EVP/JLPT/TOPIK/TOCFL", edge=BLUE)
    box(ax, 8.25, 9.35, 2.9, 0.7, "Blind solver", "answers without the key", edge=BLUE)
    arrow(ax, 3.2, 10.45, 3.55, 10.45, color=BLUE)
    arrow(ax, 6.45, 10.45, 6.8, 10.45, color=BLUE)
    arrow(ax, 5.0, 9.71, 5.0, 9.92, color=BLUE)
    arrow(ax, 8.25, 9.92, 8.25, 9.71, color=BLUE)

    ax.add_patch(plt.Polygon([[3.5, 7.4], [5.0, 8.05], [6.5, 7.4], [5.0, 6.75]], closed=True,
                             facecolor=ORANGE_BG, edgecolor=ORANGE, linewidth=1.2))
    ax.text(5.0, 7.4, "4. Review gate", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
    arrow(ax, 5.0, 8.85, 5.0, 8.07, "accept", lx=0.4)
    box(ax, 8.15, 7.4, 2.9, 0.75, "Rejected", "discarded and counted")
    arrow(ax, 8.15, 8.85, 8.15, 7.79, "reject", lx=0.38)
    box(ax, 1.25, 7.4, 2.9, 1.2, "Review queue", "held by a rule check,\nthe solver or a\ncode-gate conflict",
        edge=ORANGE)
    arrow(ax, 3.5, 7.4, 2.67, 7.4, "held", color=ORANGE, ly=0.17)

    box(ax, 5.0, 5.55, 3.6, 0.75, "5. Duplicate check", "text, question and options")
    arrow(ax, 5.0, 6.75, 5.0, 5.94, "passed", lx=0.42)
    # damida 2026-11-13: duplicate -> Rejected as a right-angle elbow (supervisor)
    ax.plot([6.8, 8.15], [5.55, 5.55], color=MUTED, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(8.15, 7.01), xytext=(8.15, 5.55),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=2, mutation_scale=10))
    ax.text(7.475, 5.72, "duplicate", fontsize=6.8, color=MUTED, ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    box(ax, 5.0, 4.1, 3.6, 0.75, "6. Audio (listening items)", "text-to-speech")
    arrow(ax, 5.0, 5.16, 5.0, 4.49)
    box(ax, 5.0, 2.55, 4.4, 0.95, "7. Item bank", "items with IRT fields\nChinese: twin bank in the other script",
        edge=GREEN, face=GREEN_BG)
    arrow(ax, 5.0, 3.71, 5.0, 3.04)
    for o in outs:
        fig.savefig(o, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:] or ["pipeline_flow.png"])
