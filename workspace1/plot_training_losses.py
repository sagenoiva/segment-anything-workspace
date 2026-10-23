#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot training-loss and validation Macro-F1 histories."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


EXPERIMENTS = [
    {
        "label": "SAM 对象级 80/20",
        "history": Path(r"workspace7\field2\training_history.json"),
        "metrics": Path(r"workspace7\field2\metrics.json"),
        "color": "#2F80ED",
    },
    {
        "label": "SAM 瓦片切片 80/20",
        "history": Path(r"workspace7\field2\tileclip_80_20\training_history.json"),
        "metrics": Path(r"workspace7\field2\tileclip_80_20\metrics.json"),
        "color": "#27AE60",
    },
    {
        "label": "SAM 瓦片切片 20/80",
        "history": Path(r"workspace7\field2\train20_predict80\training_history.json"),
        "metrics": Path(r"workspace7\field2\train20_predict80\metrics.json"),
        "color": "#E67E22",
    },
    {
        "label": "高光谱 20/80",
        "history": Path(r"workspace9_多光谱mlp\training_history.json"),
        "metrics": Path(r"workspace9_多光谱mlp\metrics.json"),
        "color": "#C0392B",
    },
]

OUTPUT = Path(r"workspace9_多光谱mlp\loss_comparison_all_experiments.png")


def moving_average(values, window):
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="valid")


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (loss_ax, metric_ax) = plt.subplots(
        2,
        1,
        figsize=(15, 11),
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    fig.patch.set_facecolor("#11161A")

    for ax in (loss_ax, metric_ax):
        ax.set_facecolor("#182027")
        ax.grid(True, color="#38434C", alpha=0.45)
        ax.tick_params(colors="#DDE3E8")
        for spine in ax.spines.values():
            spine.set_color("#4B5862")

    for experiment in EXPERIMENTS:
        history = json.loads(
            experiment["history"].read_text(encoding="utf-8")
        )
        metrics = json.loads(
            experiment["metrics"].read_text(encoding="utf-8")
        )
        epochs = np.asarray([row["epoch"] for row in history])
        losses = np.asarray([row["train_loss"] for row in history])
        macro_f1 = np.asarray([row["val_macro_f1"] for row in history])
        best_epoch = int(metrics.get("best_epoch", 0))
        color = experiment["color"]

        loss_ax.plot(
            epochs,
            losses,
            color=color,
            linewidth=1.0,
            alpha=0.25,
        )
        window = min(15, max(3, len(losses) // 8))
        smooth_loss = moving_average(losses, window)
        smooth_epochs = epochs[window - 1:]
        loss_ax.plot(
            smooth_epochs,
            smooth_loss,
            color=color,
            linewidth=2.4,
            label=f"{experiment['label']}（最佳 epoch={best_epoch}）",
        )
        if best_epoch:
            loss_ax.axvline(
                best_epoch,
                color=color,
                linestyle="--",
                linewidth=1.0,
                alpha=0.45,
            )

        metric_ax.plot(
            epochs,
            macro_f1,
            color=color,
            linewidth=1.0,
            alpha=0.25,
        )
        window = min(15, max(3, len(macro_f1) // 8))
        smooth_score = moving_average(macro_f1, window)
        smooth_epochs = epochs[window - 1:]
        metric_ax.plot(
            smooth_epochs,
            smooth_score,
            color=color,
            linewidth=2.2,
            label=experiment["label"],
        )
        if best_epoch:
            metric_ax.axvline(
                best_epoch,
                color=color,
                linestyle="--",
                linewidth=1.0,
                alpha=0.45,
            )

    loss_ax.set_title(
        "训练损失曲线：不同特征与数据划分实验",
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
    metric_ax.set_title(
        "验证集 Macro-F1（细线为原始值，粗线为滑动平均）",
        color="#F4F7F9",
        fontsize=17,
        pad=10,
    )
    metric_ax.set_ylabel("Macro-F1", color="#DDE3E8", fontsize=14)
    metric_ax.set_xlabel("Epoch", color="#DDE3E8", fontsize=13)

    fig.text(
        0.5,
        0.012,
        "注：各实验的数据规模、特征和类别权重不同，损失绝对值不能直接等价比较。",
        ha="center",
        color="#9EABB5",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.2)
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
