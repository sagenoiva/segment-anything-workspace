#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare SAM, original hyperspectral, and repeated-512 histories."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


CASES = [
    (
        "SAM 512维",
        r"workspace9_多光谱mlp\train80_predict20\sam\training_history.json",
        r"workspace9_多光谱mlp\train80_predict20\sam\metrics.json",
        "#2F80ED",
    ),
    (
        "高光谱 144维",
        r"workspace9_多光谱mlp\train80_predict20\spectral\training_history.json",
        r"workspace9_多光谱mlp\train80_predict20\spectral\metrics.json",
        "#C0392B",
    ),
    (
        "高光谱复制到512维",
        r"workspace9_多光谱mlp\hyperspectral_repeat512_80_20\training_history.json",
        r"workspace9_多光谱mlp\hyperspectral_repeat512_80_20\metrics.json",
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
        history = json.loads(Path(history_path).read_text(encoding="utf-8"))
        report = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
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
        best_epoch = report["best_epoch"]
        loss_ax.axvline(best_epoch, color=color, linestyle="--", alpha=0.3)
        acc_ax.axvline(best_epoch, color=color, linestyle="--", alpha=0.3)

    loss_ax.set_title(
        "高光谱特征复制到512维：训练损失对比",
        fontsize=19,
        fontweight="bold",
    )
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Training loss")
    loss_ax.grid(True, alpha=0.25)
    loss_ax.legend()

    acc_ax.set_title(
        "高光谱特征复制到512维：验证准确率对比",
        fontsize=19,
        fontweight="bold",
    )
    acc_ax.set_xlabel("Epoch")
    acc_ax.set_ylabel("Validation accuracy")
    acc_ax.grid(True, alpha=0.25)
    acc_ax.legend()

    fig.tight_layout()
    output = Path(
        r"workspace9_多光谱mlp\hyperspectral_repeat512_80_20"
        r"\loss_accuracy_comparison.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
