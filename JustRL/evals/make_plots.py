#!/usr/bin/env python3
"""
Generate training trajectory and batch-size comparison plots from TensorBoard logs.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB_ROOT = "/pasteur2/u/yuhuiz/hercy/GRESO/tensorboard/grpo_2k"
OUT_DIR  = "/pasteur2/u/yuhuiz/hercy/JustRL/evals/plots"
os.makedirs(OUT_DIR, exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────

def load_scalar(tb_dir, tag):
    ea = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        return [], []
    events = ea.Scalars(tag)
    steps  = [e.step for e in events]
    vals   = [e.value for e in events]
    return steps, vals


def smooth(values, alpha=0.15):
    """Exponential moving average (smaller alpha = smoother)."""
    out, s = [], None
    for v in values:
        s = v if s is None else alpha * v + (1 - alpha) * s
        out.append(s)
    return out


# ── colour / style palette ───────────────────────────────────────────────────

PALETTE = {
    "exp1_500_2k": "#2196F3",   # blue
    "exp1_500_4k": "#FF5722",   # deep-orange
    "exp1_250":    "#9E9E9E",   # grey  (reference)
    "b8n8":  "#2196F3",         # blue  (baseline)
    "b8n4":  "#4CAF50",         # green
    "b16n4": "#FF9800",         # orange
    "b16n8": "#9C27B0",         # purple
    "b32n8": "#F44336",         # red
}

DASH = {
    "exp1_500_2k": "-",
    "exp1_500_4k": "-",
    "exp1_250":    "--",
    "b8n8":  "-",
    "b8n4":  "--",
    "b16n4": "-.",
    "b16n8": ":",
    "b32n8": (0, (3, 1, 1, 1)),
}

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — 500-step training trajectories
# ─────────────────────────────────────────────────────────────────────────────

EXPS_500 = {
    "exp1_500_2k": (
        "GRPO 500 steps — 2k × 2 epochs",
        f"{TB_ROOT}/exp_grpo_500step_2k_20260310_063551",
    ),
    "exp1_500_4k": (
        "GRPO 500 steps — 4k × 1 epoch",
        f"{TB_ROOT}/exp_grpo_500step_4k_20260310_182819",
    ),
    "exp1_250": (
        "GRPO 250 steps — 2k × 1 epoch (baseline)",
        f"{TB_ROOT}/exp1_grpo_2k_20260310_032613",
    ),
}

METRICS_500 = [
    ("val/test_score/HuggingFaceH4/MATH-500", "MATH-500 Val Accuracy",   True,  False),
    ("val/test_score/dapo_math",              "DAPOMath Val Accuracy",   True,  False),
    ("reward/mean",                           "Mean Reward (train)",     False, True),
    ("reward/all_correct_ratio",              "All-Correct Ratio (train)", False, True),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Training Trajectories — 500-step Experiments", fontsize=14, fontweight="bold")
axes = axes.flatten()

for ax, (tag, ylabel, is_val, do_smooth) in zip(axes, METRICS_500):
    for key, (label, tb_dir) in EXPS_500.items():
        steps, vals = load_scalar(tb_dir, tag)
        if not steps:
            print(f"  [WARN] {key}: tag '{tag}' not found")
            continue
        color = PALETTE[key]
        ls    = DASH[key]
        lw    = 2.0
        alpha_line = 1.0 if key != "exp1_250" else 0.7

        if do_smooth and len(vals) > 5:
            smooth_vals = smooth(vals, alpha=0.4)
            ax.plot(steps, smooth_vals, color=color, linestyle=ls,
                    linewidth=lw, alpha=alpha_line, label=label, zorder=3)
            ax.fill_between(steps, vals, smooth_vals,
                            alpha=0.1, color=color, zorder=2)
        else:
            ax.plot(steps, vals, color=color, linestyle=ls,
                    linewidth=lw, alpha=alpha_line, label=label, zorder=3)
            if do_smooth and len(vals) <= 5:
                ax.scatter(steps, vals, color=color, s=30, zorder=4)

    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(ylabel, fontsize=11)
    ax.legend(fontsize=8, loc="lower right" if is_val else "upper left")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    if is_val:
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))

plt.tight_layout()
plot1_path = f"{OUT_DIR}/plot1_500step_trajectory.pdf"
fig.savefig(plot1_path, bbox_inches="tight", dpi=150)
plot1_png = plot1_path.replace(".pdf", ".png")
fig.savefig(plot1_png, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved: {plot1_path}")
print(f"Saved: {plot1_png}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Batch-size / rollout ablation
# ─────────────────────────────────────────────────────────────────────────────

EXPS_BATCH = {
    "b8n8":  ("b=8, n=8  (baseline, 64 seqs/step)",
               f"{TB_ROOT}/exp1_grpo_2k_20260310_032613"),
    "b8n4":  ("b=8,  n=4  (32 seqs/step)",
               f"{TB_ROOT}/exp_grpo_b8_n4_250step_2k_20260310_180807"),
    "b16n4": ("b=16, n=4  (64 seqs/step)",
               f"{TB_ROOT}/exp_grpo_b16_n4_250step_2k_20260310_180807"),
    "b16n8": ("b=16, n=8  (128 seqs/step)",
               f"{TB_ROOT}/exp_grpo_b16_n8_250step_2k_20260310_181311"),
    "b32n8": ("b=32, n=8  (256 seqs/step)",
               f"{TB_ROOT}/exp_grpo_b32_n8_250step_2k_20260310_181311"),
}

METRICS_BATCH = [
    ("val/test_score/HuggingFaceH4/MATH-500", "MATH-500 Val Accuracy",   True,  False),
    ("val/test_score/dapo_math",              "DAPOMath Val Accuracy",   True,  False),
    ("reward/mean",                           "Mean Reward (train)",     False, True),
    ("reward/all_correct_ratio",              "All-Correct Ratio (train)", False, True),
]

fig2, axes2 = plt.subplots(2, 2, figsize=(12, 8))
fig2.suptitle("Rollout Batch-Size Ablation (250 steps, 2k data)", fontsize=14, fontweight="bold")
axes2 = axes2.flatten()

for ax, (tag, ylabel, is_val, do_smooth) in zip(axes2, METRICS_BATCH):
    for key, (label, tb_dir) in EXPS_BATCH.items():
        steps, vals = load_scalar(tb_dir, tag)
        if not steps:
            print(f"  [WARN] {key}: tag '{tag}' not found")
            continue
        color = PALETTE[key]
        ls    = DASH[key]
        lw    = 2.2 if key == "b8n8" else 1.8

        if do_smooth and len(vals) > 5:
            smooth_vals = smooth(vals, alpha=0.4)
            ax.plot(steps, smooth_vals, color=color, linestyle=ls,
                    linewidth=lw, label=label, zorder=3)
            ax.fill_between(steps, vals, smooth_vals,
                            alpha=0.1, color=color, zorder=2)
        else:
            ax.plot(steps, vals, color=color, linestyle=ls,
                    linewidth=lw, label=label, zorder=3)

    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(ylabel, fontsize=11)
    ax.legend(fontsize=8, loc="lower right" if is_val else "upper left")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    if is_val:
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))

plt.tight_layout()
plot2_path = f"{OUT_DIR}/plot2_batchsize_ablation.pdf"
fig2.savefig(plot2_path, bbox_inches="tight", dpi=150)
plot2_png = plot2_path.replace(".pdf", ".png")
fig2.savefig(plot2_png, bbox_inches="tight", dpi=150)
plt.close(fig2)
print(f"Saved: {plot2_path}")
print(f"Saved: {plot2_png}")


# ─────────────────────────────────────────────────────────────────────────────
# HERO plots — single panel, publication style
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# Hero 1: MATH-500 val accuracy, 500-step trajectory
fig_h1, ax_h1 = plt.subplots(figsize=(6, 4))

for key, (label, tb_dir) in EXPS_500.items():
    steps, vals = load_scalar(tb_dir, "val/test_score/HuggingFaceH4/MATH-500")
    if not steps:
        continue
    color = PALETTE[key]
    ls    = DASH[key]
    lw    = 2.0 if key != "exp1_250" else 1.5
    alpha_fill = 0.15 if key != "exp1_250" else 0.07
    sv = smooth(vals, alpha=0.25)
    ax_h1.plot(steps, sv, color=color, linestyle=ls, linewidth=lw, label=label, zorder=3)
    ax_h1.fill_between(steps, vals, sv, alpha=alpha_fill, color=color, zorder=2)
    # mark final point
    ax_h1.scatter([steps[-1]], [sv[-1]], color=color, s=50, zorder=5)

ax_h1.set_xlabel("Training Step")
ax_h1.set_ylabel("MATH-500 Validation Accuracy")
ax_h1.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
ax_h1.legend(loc="lower right")
ax_h1.grid(True, alpha=0.3, linestyle=":")
ax_h1.spines[["top", "right"]].set_visible(False)
ax_h1.set_title("GRPO 500-step Training: 2k×2 Epochs vs. 4k×1 Epoch")
plt.tight_layout()
h1_path = f"{OUT_DIR}/hero1_500step_math500.png"
fig_h1.savefig(h1_path, bbox_inches="tight", dpi=200)
plt.close(fig_h1)
print(f"Saved: {h1_path}")

# Hero 2: MATH-500 val accuracy, batch-size ablation
fig_h2, ax_h2 = plt.subplots(figsize=(6, 4))

for key, (label, tb_dir) in EXPS_BATCH.items():
    steps, vals = load_scalar(tb_dir, "val/test_score/HuggingFaceH4/MATH-500")
    if not steps:
        continue
    color = PALETTE[key]
    ls    = DASH[key]
    lw    = 2.2 if key == "b8n8" else 1.8
    sv = smooth(vals, alpha=0.3)
    ax_h2.plot(steps, sv, color=color, linestyle=ls, linewidth=lw, label=label, zorder=3)
    ax_h2.fill_between(steps, vals, sv, alpha=0.1, color=color, zorder=2)
    ax_h2.scatter([steps[-1]], [sv[-1]], color=color, s=50, zorder=5)

ax_h2.set_xlabel("Training Step")
ax_h2.set_ylabel("MATH-500 Validation Accuracy")
ax_h2.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
ax_h2.legend(loc="lower right", fontsize=8)
ax_h2.grid(True, alpha=0.3, linestyle=":")
ax_h2.spines[["top", "right"]].set_visible(False)
ax_h2.set_title("Rollout Batch-Size Ablation (250 steps, 2k data)")
plt.tight_layout()
h2_path = f"{OUT_DIR}/hero2_batchsize_math500.png"
fig_h2.savefig(h2_path, bbox_inches="tight", dpi=200)
plt.close(fig_h2)
print(f"Saved: {h2_path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Qwen3-1.7B vs Qwen2.5-Math-1.5B cross-model comparison
# ─────────────────────────────────────────────────────────────────────────────
# Tag schemas differ between trainer versions:
#   Old (Qwen2.5 / Qwen3-GRESO): val/test_score/<dataset>
#   New (Qwen3 GRPO / DiffWeight): val-core/<dataset>/acc/mean@1

def load_scalar_multi(tb_dir, *tags):
    """Try multiple tag names in order, return first hit."""
    ea = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    ea.Reload()
    available = ea.Tags()["scalars"]
    for tag in tags:
        if tag in available:
            events = ea.Scalars(tag)
            return [e.step for e in events], [e.value for e in events]
    return [], []


MATH500_TAGS = (
    "val/test_score/HuggingFaceH4/MATH-500",     # old schema
    "val-core/HuggingFaceH4/MATH-500/acc/mean@1", # new schema
)
DAPO_TAGS = (
    "val/test_score/dapo_math",
    "val-core/dapo_math/acc/mean@1",
)

EXPS_XMODEL = {
    # (label, tb_dir, linestyle, color, marker)
    "q25_grpo":       ("Qwen2.5-Math-1.5B GRPO",            f"{TB_ROOT}/exp1_grpo_2k_20260310_032613",                             "-",  "#1565C0", "o"),
    "q25_diffweight": ("Qwen2.5-Math-1.5B GRPO+DiffWeight",  f"{TB_ROOT}/exp3_grpo_diffweight_2k_20260310_032613",                  "--", "#1565C0", "s"),
    "q25_greso":      ("Qwen2.5-Math-1.5B GRPO+GRESO",       f"{TB_ROOT}/exp2_grpo_greso_2k_20260310_032613",                       ":",  "#1565C0", "^"),
    "q3_grpo":        ("Qwen3-1.7B GRPO",                    f"{TB_ROOT}/exp_grpo_qwen3_1.7b_250step_2k_20260310_223543",           "-",  "#B71C1C", "o"),
    "q3_diffweight":  ("Qwen3-1.7B GRPO+DiffWeight",         f"{TB_ROOT}/exp_diffweight_qwen3_1.7b_250step_2k_20260311_021714",    "--", "#B71C1C", "s"),
    "q3_greso":       ("Qwen3-1.7B GRPO+GRESO",              f"{TB_ROOT}/exp_greso_qwen3_1.7b_250step_2k_20260310_225555",         ":",  "#B71C1C", "^"),
}

fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig3.suptitle("Qwen3-1.7B vs. Qwen2.5-Math-1.5B — Validation Accuracy (250 steps, 2k data)",
              fontsize=13, fontweight="bold")

for ax, (ds_tags, ds_label) in zip(axes3, [
    (MATH500_TAGS, "MATH-500 Validation Accuracy"),
    (DAPO_TAGS,    "DAPOMath Validation Accuracy"),
]):
    handles = []
    for key, (label, tb_dir, ls, color, marker) in EXPS_XMODEL.items():
        steps, vals = load_scalar_multi(tb_dir, *ds_tags)
        if not steps:
            print(f"  [WARN] {key}: no data for {ds_label}")
            continue
        sv = smooth(vals, alpha=0.3)
        lw = 2.2 if "grpo" in key and "diff" not in key and "greso" not in key else 1.8
        h, = ax.plot(steps, sv, color=color, linestyle=ls, linewidth=lw, label=label, zorder=3)
        ax.fill_between(steps, vals, sv, alpha=0.1, color=color, zorder=2)
        ax.scatter([steps[-1]], [sv[-1]], color=color, marker=marker, s=60, zorder=5)
        handles.append(h)

    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel(ds_label, fontsize=10)
    ax.set_title(ds_label, fontsize=11)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)

    # Split legend: blue (Qwen2.5) on top, red (Qwen3) below
    ax.legend(fontsize=8, loc="lower right", ncol=1)

# Add a color legend annotation
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color="#1565C0", lw=2, label="Qwen2.5-Math-1.5B"),
    Line2D([0], [0], color="#B71C1C", lw=2, label="Qwen3-1.7B"),
    Line2D([0], [0], color="grey", lw=2, ls="-",  label="GRPO (baseline)"),
    Line2D([0], [0], color="grey", lw=2, ls="--", label="+ DiffWeight"),
    Line2D([0], [0], color="grey", lw=2, ls=":",  label="+ GRESO"),
]
fig3.legend(handles=legend_elements, loc="lower center", ncol=5, fontsize=9,
            bbox_to_anchor=(0.5, -0.04), frameon=True)

plt.tight_layout(rect=[0, 0.04, 1, 1])
p3_path = f"{OUT_DIR}/plot3_qwen3_comparison.png"
fig3.savefig(p3_path, bbox_inches="tight", dpi=200)
p3_pdf  = p3_path.replace(".png", ".pdf")
fig3.savefig(p3_pdf, bbox_inches="tight")
plt.close(fig3)
print(f"Saved: {p3_path}")
print(f"Saved: {p3_pdf}")
