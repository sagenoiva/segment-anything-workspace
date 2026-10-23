#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare SAM and hyperspectral 20/80 training histories."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


CASES = [
    {
        "label": "SAM 瓦片切片 20/80",
        "history": Path(
            r"workspace7\field2\train20_predict80\training_history.json"
        ),
        "metrics": Path(
            r"workspace7\field2\train20_predict80\metrics.json"
        ),
        "color": "#2F80ED",
    },
    {
        "label": "高光谱 20/80",
        "history": Path(r"workspace9_多光谱mlp\training_history.json"),
        "metrics": Path(r"workspace9_多光谱mlp\metrics.json"),
        "color": "#C0392B",
    },
]

OUTPUT = Path(
    r"workspace9_多光谱mlp\loss_accuracy_comparison_20_80.png"
)


def moving_average(values, window):
    if len(values) < window or window <= 1:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="valid")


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
        figsize=(15, 11),
        gridspec_kw={"height_ratios": [1.2, 1.0]},
    )
    fig.patch.set_facecolor("#11161A")
    for ax in (loss_ax, acc_ax):
        ax.set_facecolor("#182027")
        ax.grid(True, color="#39454E", alpha=0.45)
        ax.tick_params(colors="#DDE3E8")
        for spine in ax.spines.values():
            spine.set_color("#4B5862")

    for case in CASES:
        history = json.loads(
            case["history"].read_text(encoding="utf-8")
        )
        report = json.loads(
            case["metrics"].read_text(encoding="utf-8")
        )
        epochs = np.asarray([row["epoch"] for row in history])
        losses = np.asarray([row["train_loss"] for row in history])
        accuracy = np.asarray([row["val_accuracy"] for row in history])
        best_epoch = int(report["best_epoch"])
        color = case["color"]

        loss_ax.plot(
            epochs,
            losses,
            color=color,
            linewidth=1.0,
            alpha=0.25,
        )
        window = min(15, max(3, len(losses) // 12))
        loss_ax.plot(
            epochs[window - 1 :],
            moving_average(losses, window),
            color=color,
            linewidth=2.4,
            label=f"{case['label']}（最佳 epoch={best_epoch}）",
        )
        loss_ax.axvline(
            best_epoch,
            color=color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.45,
        )

        acc_ax.plot(
            epochs,
            accuracy,
            color=color,
            linewidth=1.0,
            alpha=0.22,
        )
        acc_ax.plot(
            epochs[window - 1 :],
            moving_average(accuracy, window),
            color=color,
            linewidth=2.4,
            label=case["label"],
        )
        acc_ax.axvline(
            best_epoch,
            color=color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.45,
        )

    loss_ax.set_title(
        "20% 训练 / 80% 验证：训练损失对比",
        color="#F4F7F9",
        fontsize=21,
        fontweight="bold",
        pad=14,
    )
    loss_ax.set_ylabel("训练损失", color="#DDE3E8", fontsize=14)
    loss_ax.set_xlabel("Epoch", color="#DDE3E8", fontsize=13)
    loss_ax.legend(
        loc="upper right",
        facecolor="#11161A",
        edgecolor="#43515C",
        labelcolor="#EDF1F4",
        fontsize=12,
    )

    acc_ax.set_title(
        "20% 训练 / 80% 验证：验证准确率对比",
        color="#F4F7F9",
        fontsize=19,
        fontweight="bold",
        pad=12,
    )
    acc_ax.set_ylabel("Validation accuracy", color="#DDE3E8", fontsize=14)
    acc_ax.set_xlabel("Epoch", color="#DDE3E8", fontsize=13)
    acc_ax.legend(
        loc="lower right",
        facecolor="#11161A",
        edgecolor="#43515C",
        labelcolor="#EDF1F4",
        fontsize=12,
    )

    fig.text(
        0.5,
        0.012,
        "SAM 训练集 396 个片段；高光谱训练集 320 个对象；细线为原始值，粗线为滑动平均。",
        ha="center",
        color="#9EABB5",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.4)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT,
        dpi=180,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
    )
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
