import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import numpy as np

# ── Data ──────────────────────────────────────────────────────────────────────
models = [
    "ViT-B/16",
    "MobileNet-V2",
    "MobileNet-V3-Small",
    "ResNet-50",
    "MobileNet-V3-Large",
    "ShuffleNet-V2-x1.0",
    "EfficientNet-B0\n(Baseline)",
    "EfficientNet-B2\n(Cosine+LS)",
    "DenseNet-121\n(Cosine+LS)",
    "EfficientNet-B0\n(Cosine+LS)",
    "EfficientNet-B1\n(Cosine+LS)",
    "EfficientNet-B1\n+ Transformer\nHybrid",
]

accuracies = [61.58, 83.16, 86.84, 87.37, 87.89, 89.74,
              91.58, 92.63, 92.63, 93.16, 93.42, 93.68]

phases = [
    "Baseline", "Baseline", "Baseline", "Baseline", "Baseline", "Baseline",
    "Baseline",
    "Cosine+LS", "Cosine+LS", "Cosine+LS", "Cosine+LS", "Cosine+LS",
]

# ── Palette ───────────────────────────────────────────────────────────────────
BASELINE_COLOR  = "#4F8EF7"   # blue
ADVANCED_COLOR  = "#A259FF"   # violet
BEST_COLOR      = "#00D4AA"   # teal-green  (best model highlight)
BG_COLOR        = "#0F1117"
PANEL_COLOR     = "#1A1D27"
GRID_COLOR      = "#2A2D3A"
TEXT_COLOR      = "#E8EAF0"
SUBTEXT_COLOR   = "#9CA3B0"
ACCENT_COLOR    = "#FFD166"

bar_colors = []
for i, (p, a) in enumerate(zip(phases, accuracies)):
    if i == len(models) - 1:          # best model
        bar_colors.append(BEST_COLOR)
    elif p == "Baseline":
        bar_colors.append(BASELINE_COLOR)
    else:
        bar_colors.append(ADVANCED_COLOR)

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(PANEL_COLOR)

# Index positions
x = np.arange(len(models))
bar_width = 0.60

bars = ax.bar(x, accuracies, width=bar_width, color=bar_colors,
              zorder=3, linewidth=0, clip_on=False)

# Gradient-like edge highlight on each bar
for bar, col in zip(bars, bar_colors):
    bar.set_edgecolor(col)
    bar.set_linewidth(0)

# ── Value labels on bars ──────────────────────────────────────────────────────
for bar, acc in zip(bars, accuracies):
    ypos = bar.get_height() + 0.25
    ax.text(bar.get_x() + bar.get_width() / 2, ypos,
            f"{acc:.2f}%",
            ha="center", va="bottom",
            fontsize=9.5, fontweight="bold",
            color=TEXT_COLOR, zorder=5)

# ── Best model annotation ──────────────────────────────────────────────────────
best_idx = len(models) - 1
ax.annotate(
    "  ★  Best Model\n  93.68% Acc",
    xy=(x[best_idx], accuracies[best_idx] + 0.25),
    xytext=(x[best_idx] - 0.3, accuracies[best_idx] + 3.8),
    fontsize=9, fontweight="bold", color=BEST_COLOR,
    arrowprops=dict(arrowstyle="->", color=BEST_COLOR, lw=1.5),
    zorder=6,
)

# ── Axes styling ──────────────────────────────────────────────────────────────
ax.set_xlim(-0.65, len(models) - 0.35)
ax.set_ylim(55, 100)

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=8.5, color=TEXT_COLOR,
                   linespacing=1.3)
ax.tick_params(axis="x", which="both", length=0, pad=8)

ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
for lbl in ax.get_yticklabels():
    lbl.set_fontsize(9)
    lbl.set_color(SUBTEXT_COLOR)
ax.tick_params(axis="y", which="both", length=0)

# Spine styling
for spine in ax.spines.values():
    spine.set_visible(False)

# Grid
ax.yaxis.grid(True, which="major", color=GRID_COLOR,
              linewidth=0.8, linestyle="--", zorder=0)
ax.yaxis.grid(True, which="minor", color=GRID_COLOR,
              linewidth=0.3, linestyle=":", zorder=0)
ax.set_axisbelow(True)

# ── Phase separator line ───────────────────────────────────────────────────────
# Between index 6 (last baseline) and 7 (first cosine+ls)
sep_x = (x[6] + x[7]) / 2
ax.axvline(sep_x, color=GRID_COLOR, lw=1.5, linestyle="--", zorder=2)
ax.text(sep_x - 0.08, 57.5, "Baseline →",
        ha="right", fontsize=8, color=SUBTEXT_COLOR, fontstyle="italic")
ax.text(sep_x + 0.08, 57.5, "← Advanced Training",
        ha="left", fontsize=8, color=SUBTEXT_COLOR, fontstyle="italic")

# ── Labels & title ────────────────────────────────────────────────────────────
ax.set_ylabel("Test Accuracy (%)", fontsize=11,
              color=SUBTEXT_COLOR, labelpad=12)
ax.set_xlabel("Model Architecture", fontsize=11,
              color=SUBTEXT_COLOR, labelpad=14)

fig.text(0.5, 0.97,
         "Waste Classification — Model Accuracy Comparison",
         ha="center", va="top",
         fontsize=15, fontweight="bold", color=TEXT_COLOR)
fig.text(0.5, 0.925,
         "Evaluated across Baseline and Advanced Training (Cosine LR + Label Smoothing) phases",
         ha="center", va="top",
         fontsize=9.5, color=SUBTEXT_COLOR)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(color=BASELINE_COLOR, label="Baseline Training"),
    mpatches.Patch(color=ADVANCED_COLOR, label="Cosine LR + Label Smoothing"),
    mpatches.Patch(color=BEST_COLOR,     label="Best Model (EfficientNet-B1 + Transformer Hybrid)"),
]
ax.legend(
    handles=legend_patches,
    loc="lower right",
    fontsize=9,
    facecolor=BG_COLOR,
    edgecolor=GRID_COLOR,
    labelcolor=TEXT_COLOR,
    framealpha=0.85,
    borderpad=0.8,
)

# ── Subtle horizontal reference line at 90 % ──────────────────────────────────
ax.axhline(90, color=ACCENT_COLOR, linewidth=0.8,
           linestyle="--", alpha=0.45, zorder=1)
ax.text(len(models) - 0.4, 90.25, "90 %",
        ha="right", fontsize=8, color=ACCENT_COLOR, alpha=0.7)

plt.tight_layout(rect=[0, 0, 1, 0.91])

out_path = r"e:\Python\10th sem\waste2\model_accuracy_comparison.png"
plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
print(f"[OK] Saved -> {out_path}")
plt.show()
