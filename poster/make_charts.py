"""Charts for the Knowing Before Saying poster, drawn in the poster's palette.

Usage: python3 poster/make_charts.py     (writes poster/img_kbs/q1_setups.png, q2_erase.png, q3_layers.png)

Data sources:
  Q1  The paper's per-cell table (appendix, tab:cells): stated-confidence and probe AUROC for
      16 setups (4 models x 4 tasks), from the matrix capture. Copied in below as numbers; the
      per-record data for the non-Mistral matrix cells is not in this repository.
  Q2  interp/results/fix_mistral_math/steer_ablation.json (Mistral x MATH, 150 held-out records,
      mode amplify, greedy turn 3): per gain, the AUROC of stated confidence and the mean stated
      confidence on right and on wrong answers, for w-hat and for the norm-matched random
      direction (the random direction at g = 4 broke generation, so it has no point there).
  Q3  poster/data/layer_curve_math.json: probe AUROC by layer on the MATH recaptures (750
      records per model, grouped five-fold, mean over folds), read from the vector paths of the
      paper's layer figure (fig:layers). These recaptures are later than the matrix capture
      behind Q1, so a model's value at its 70% layer differs a little between Q1 and Q3.
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "img_kbs")

ORANGE, INK, GRAY, LINE = "#F87248", "#131318", "#737382", "#B8B8C0"
GREEN, RED, STATED = "#2F9E6E", "#D04A3A", "#9C9CA8"

# Helvetica if present, else a metric twin, else matplotlib's default
for fam in ("Helvetica", "Liberation Sans", "Arial"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": LINE,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})

# ---- Q1: stated confidence vs probe, one dot pair per setup --------------------------------
TASKS = ["MMLU-Pro", "MATH", "GPQA", "Geometry"]
MODELS = ["Gemma-4", "Qwen3.6", "GLM", "Mistral"]
FULL = {"Gemma-4": "Gemma-4-26B", "Qwen3.6": "Qwen3.6-27B", "GLM": "GLM-4.7-Flash", "Mistral": "Mistral-Small-24B"}
CELLS = {  # (stated, probe), tab:cells
    "Gemma-4": [(0.76, 0.74), (0.57, 0.75), (0.80, 0.75), (0.66, 0.71)],
    "Qwen3.6": [(0.74, 0.75), (0.59, 0.90), (0.61, 0.81), (0.87, 0.70)],
    "GLM":     [(0.67, 0.85), (0.70, 0.95), (0.54, 0.70), (0.66, 0.95)],
    "Mistral": [(0.67, 0.74), (0.79, 0.83), (0.57, 0.57), (0.65, 0.80)],
}


def q1():
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 3.7), dpi=240, sharey=True)
    for t, ax in enumerate(axes):
        for m, model in enumerate(MODELS):
            s, p = CELLS[model][t]
            yy = len(MODELS) - 1 - m
            win = p > s
            ax.plot([s, p], [yy, yy], color=ORANGE if win else LINE, lw=3.2, zorder=1, solid_capstyle="round")
            ax.scatter([s], [yy], s=110, color=STATED, zorder=2, edgecolor="white", linewidth=1.2)
            ax.scatter([p], [yy], s=110, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.2)
        ax.axvline(0.5, color=GRAY, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_xlim(0.45, 1.0)
        ax.set_xticks([0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.5", "0.75", "1"], fontsize=14)
        ax.set_title(TASKS[t], fontsize=17, fontweight="bold", color=INK, pad=8)
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ECECEF", lw=0.8)
        ax.set_axisbelow(True)
        if t == 1:  # MATH: where the gap is largest
            ax.set_facecolor("#FFF6F2")
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([FULL[m] for m in MODELS[::-1]], fontsize=15, fontweight="bold", color=INK)
    axes[0].text(0.5, -0.55, "chance", color=GRAY, fontsize=12, ha="left", va="bottom")
    fig.supxlabel("AUROC at predicting the model's own correctness", fontsize=15, color=INK, y=0.02)
    h1 = plt.Line2D([], [], marker="o", ls="", ms=10, color=STATED, label="stated confidence")
    h2 = plt.Line2D([], [], marker="o", ls="", ms=10, color=ORANGE, label="probe on the hidden state")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, frameon=False, fontsize=15, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0.03, 1, 0.87), w_pad=1.2)
    fig.savefig(os.path.join(OUT, "q1_setups.png"), facecolor="white")
    plt.close(fig)


# ---- Q2: what the model says on right vs wrong answers, as w-hat is turned down and up ------
STEER = os.path.join(HERE, "..", "interp", "results", "fix_mistral_math", "steer_ablation.json")
_res = json.load(open(STEER))["results"]
GAINS = [0.0, 0.5, 1.0, 2.0, 4.0]
RIGHT = [_res[f"steer@{g}"]["mean_conf_ok"] for g in GAINS]     # mean stated confidence, right answers
WRONG = [_res[f"steer@{g}"]["mean_conf_fail"] for g in GAINS]   # mean stated confidence, wrong answers
AUROC = [_res[f"steer@{g}"]["auroc"] for g in GAINS]
AUROC_LABEL = [f"{a:.2f}" for a in AUROC]                       # 0.56 0.81 0.84 0.85 0.82, as in tab:ablation
R_WRONG = [_res[f"random@{g}"]["mean_conf_fail"] for g in GAINS]  # random direction (None where unparseable)


def q2():
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=240)
    xs = list(range(len(GAINS)))                        # evenly spaced: the gains are settings, not a scale
    ax.fill_between(xs, WRONG, RIGHT, color=ORANGE, alpha=0.12, lw=0)
    rx = [x for x, v in zip(xs, R_WRONG) if v is not None]
    ax.plot(rx, [v for v in R_WRONG if v is not None], ls=(0, (4, 3)), color=GRAY, lw=2, marker="s", ms=6,
            label="wrong answers, random direction")
    ax.plot(xs, RIGHT, color=GREEN, lw=3, marker="o", ms=9, label="right answers")
    ax.plot(xs, WRONG, color=RED, lw=3, marker="o", ms=9, label="wrong answers")
    for x, r, w in zip(xs, RIGHT, WRONG):
        gy = (r + w) / 2 if r - w > 6 else max(r, w) + 3      # a tiny gap gets its label above the dots
        ax.text(x + 0.1, gy, f"gap {r - w:.0f}", fontsize=14, color=ORANGE, fontweight="bold",
                va="center", ha="left")
    for x, a in zip(xs, AUROC_LABEL):
        ax.text(x, 104.5, a, fontsize=14, color=INK, ha="center", va="bottom",
                fontweight="bold" if x == 0 else "normal")
    ax.text(-0.45, 104.5, "AUROC", fontsize=14, color=GRAY, ha="right", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\nerased", "0.5", "1\nuntouched", "2", "4"], fontsize=15)
    ax.set_xlim(-0.5, len(xs) - 0.4)
    ax.set_ylim(48, 104)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.tick_params(axis="y", labelsize=14)
    ax.set_xlabel("gain g on ŵ", fontsize=15)
    ax.set_ylabel("mean stated confidence (0–100)", fontsize=15)
    ax.grid(axis="y", color="#ECECEF", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=14, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "q2_erase.png"), facecolor="white")
    plt.close(fig)


# ---- Q3: probe AUROC by depth, one small panel per model ----------------------------------
def q3():
    d = json.load(open(os.path.join(HERE, "data", "layer_curve_math.json")))
    order = ["Gemma-4-26B", "Qwen3.6-27B", "GLM-4.7-Flash", "Mistral-Small-24B"]   # same order as Q1, top to bottom
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.75), dpi=240, sharey=True)
    for ax, name in zip(axes, order):
        a = d["models"][name]["auroc"]
        L = len(a) - 1
        xs = [i / L for i in range(L + 1)]
        fixed = round(d["fixed_rel_depth"] * L)
        ax.fill_between(xs, 0.5, a, color=ORANGE, alpha=0.13, lw=0)
        ax.plot(xs, a, color=ORANGE, lw=2.4, solid_joinstyle="round")
        ax.axhline(0.5, color=GRAY, lw=1, ls=(0, (3, 3)))
        ax.axvline(fixed / L, color=LINE, lw=1, ls=(0, (2, 2)))
        ax.scatter([fixed / L], [a[fixed]], s=120, color=ORANGE, edgecolor=INK, linewidth=1.6, zorder=5)
        ax.set_title(name, fontsize=14, fontweight="bold", color=INK, pad=6)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.45, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["first", "", "last"], fontsize=13)
        ax.set_yticks([0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.5", "0.75", "1"], fontsize=13)
        ax.grid(axis="y", color="#ECECEF", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].text(0.06, 0.515, "chance", color=GRAY, fontsize=11, ha="left", va="bottom")
    axes[0].annotate("our layer\n(70%)", xy=(0.7, 0.76), xytext=(0.32, 0.60), fontsize=11, color=INK,
                     ha="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
    fig.supxlabel("layer, from first to last", fontsize=14, color=INK, y=0.06)
    fig.supylabel("probe AUROC", fontsize=14, color=INK, x=0.01)
    fig.tight_layout(rect=(0.015, 0.09, 1, 1), w_pad=1.0)
    fig.savefig(os.path.join(OUT, "q3_layers.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    q1()
    q2()
    q3()
    print("wrote q1_setups.png, q2_erase.png and q3_layers.png in", OUT)
