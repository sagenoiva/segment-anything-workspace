#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare SAM, hyperspectral, and combined 80/20 training curves."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


CASES = [
    (
        "SAM",
        r"workspace9_多光谱mlp\train80_predict20\sam\training_history.json",
        r"workspace9_多光谱mlp\train80_predict20\sam\metrics.json",
        "#2F80ED",
    ),
    (
        "高光谱",
        r"workspace9_多光谱mlp\train80_predict20\spectral\training_history.json",
        r"workspace9_多光谱mlp\train80_predict20\spectral\metrics.json",
        "#C0392B",
    ),
    (
        "SAM + 高光谱",
        r"workspace9_多光谱mlp\combined_80_20\training_history.json",
        r"workspace9_多光谱mlp\combined_80_20\metrics.json",
        "#27AE60",
    ),
]


def main():
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (loss_ax, acc_ax) = plt.subplots(
        2,
        1,
        figsize=(14, 10),
        gridspec_kw={"height_ratios": [1.2, 1.0]},
    )
    for label, history_path, metrics_path, color in CASES:
        history = json.loads(
            Path(history_path).read_text(encoding="utf-8")
        )
        metrics = json.loads(
            Path(metrics_path).read_text(encoding="utf-8")
        )
        epochs = [row["epoch"] for row in history]
        loss_ax.plot(
            epochs,
            [row["train_loss"] for row in history],
            color=color,
            linewidth=2.1,
            label=label,
        )
        acc_ax.plot(
            epochs,
            [row["val_accuracy"] for row in history],
            color=color,
            linewidth=2.1,
            label=label,
        )
        best_epoch = metrics["best_epoch"]
        loss_ax.axvline(best_epoch, color=color, linestyle="--", alpha=0.3)
        acc_ax.axvline(best_epoch, color=color, linestyle="--", alpha=0.3)

    loss_ax.set_title(
        "80% 训练 / 20% 验证：训练损失对比",
        fontsize=19,
        fontweight="bold",
    )
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Training loss")
    loss_ax.grid(True, alpha=0.25)
    loss_ax.legend()

    acc_ax.set_title(
        "80% 训练 / 20% 验证：验证准确率对比",
        fontsize=19,
        fontweight="bold",
    )
    acc_ax.set_xlabel("Epoch")
    acc_ax.set_ylabel("Validation accuracy")
    acc_ax.grid(True, alpha=0.25)
    acc_ax.legend()

    fig.tight_layout()
    output = Path(
        r"workspace9_多光谱mlp\combined_80_20"
        r"\loss_accuracy_comparison.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
