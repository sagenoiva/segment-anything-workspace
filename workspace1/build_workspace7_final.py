#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the final workspace7 AMG experiment package."""

import colorsys
import shutil
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion


SOURCE_TIF = Path(r"output\band4_10m\tile_r007_c005.tif")
ROOT = Path(r"workspace7")
FINAL = ROOT / "final"
SEG_DIR = FINAL / "01_分割结果与PNG"
TOP5_DIR = FINAL / "02_前五掩膜示意图"
COMPARE_DIR = FINAL / "03_主题对比图"

SCENARIOS = [
    (
        "置信度0.50_稳定度0.70",
        ROOT
        / "AMG_results"
        / "masks"
        / "baseline_05_07"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.30_稳定度0.70",
        ROOT
        / "AMG_results"
        / "experiments"
        / "stability"
        / "iou03_stab07"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.20_稳定度0.70",
        ROOT
        / "AMG_results"
        / "experiments"
        / "stability"
        / "iou02_stab07"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.30_稳定度0.50",
        ROOT
        / "AMG_results"
        / "masks"
        / "low_03_05"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.20_稳定度0.40",
        ROOT
        / "AMG_results"
        / "masks"
        / "low_02_04"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.30_稳定度0.80",
        ROOT
        / "AMG_results"
        / "comparison_sets"
        / "fixed_iou_0.30"
        / "stab_0.80"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.20_稳定度0.80",
        ROOT
        / "AMG_results"
        / "experiments"
        / "stability"
        / "iou02_stab08"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.80_稳定度0.90",
        ROOT
        / "AMG_results"
        / "masks"
        / "high_08_09"
        / "tile_r007_c005_segmentation.tif",
    ),
    (
        "置信度0.90_稳定度0.95",
        ROOT
        / "AMG_results"
        / "masks"
        / "high_09_095"
        / "tile_r007_c005_segmentation.tif",
    ),
]

TOP5_COLORS = [
    (245, 45, 38),
    (255, 145, 20),
    (250, 225, 25),
    (0, 220, 225),
    (215, 55, 220),
]


def load_font(size, bold=False):
    names = (
        ["msyhbd.ttc", "msyh.ttc", "simhei.ttf"]
        if bold
        else ["msyh.ttc", "simhei.ttf", "segoeui.ttf"]
    )
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def stretch_rgb(data):
    valid = data.max(axis=0) > 0
    low, high = np.percentile(data[:, valid], [2, 98])
    normalized = (data - low) / max(high - low, 1e-6)
    return (np.clip(normalized, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)


def color_for_label(label):
    hue = (int(label) * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.68, 0.95)
    return np.asarray(
        [round(red * 255), round(green * 255), round(blue * 255)],
        dtype=np.uint8,
    )


def segmentation_png(labels):
    output = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for label in np.unique(labels):
        if label >= 0:
            output[labels == label] = color_for_label(label)
    return Image.fromarray(output)


def make_top5_png(labels, rgb, scenario, output_path):
    values, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = np.argsort(counts)[::-1][:5]
    overlay = rgb.copy()
    entries = []
    for rank, index in enumerate(order, start=1):
        mask_id = int(values[index])
        mask = (labels == mask_id).astype(bool)
        color = np.asarray(TOP5_COLORS[rank - 1], dtype=np.float32)
        overlay[mask] = (
            0.70 * overlay[mask].astype(np.float32) + 0.30 * color
        ).astype(np.uint8)
        edge = mask & (~binary_erosion(mask))
        overlay[edge] = color.astype(np.uint8)
        entries.append(
            (
                rank,
                mask_id,
                100.0 * int(counts[index]) / labels.size,
            )
        )

    panel = 620
    canvas = Image.new("RGB", (1000, 720), (18, 22, 25))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(24, bold=True)
    text_font = load_font(17)
    draw.text(
        (24, 18),
        f"前5大掩膜 - {scenario}",
        font=title_font,
        fill=(245, 248, 250),
    )
    image_panel = Image.fromarray(overlay).resize(
        (panel, panel),
        resample=Image.Resampling.LANCZOS,
    )
    canvas.paste(image_panel, (24, 72))
    legend_x = 672
    legend_y = 88
    draw.text(
        (legend_x, legend_y),
        "颜色  掩膜ID   面积占比",
        font=text_font,
        fill=(235, 240, 243),
    )
    legend_y += 40
    for rank, mask_id, pct in entries:
        draw.rectangle(
            (legend_x, legend_y, legend_x + 24, legend_y + 24),
            fill=TOP5_COLORS[rank - 1],
        )
        draw.text(
            (legend_x + 38, legend_y),
            f"{mask_id:<9} {pct:6.2f}%",
            font=text_font,
            fill=(235, 240, 243),
        )
        legend_y += 56
    draw.text(
        (legend_x, legend_y + 8),
        "彩色掩膜层透明度：70%",
        font=text_font,
        fill=(180, 190, 198),
    )
    canvas.save(output_path)


def comparison_sheet(items, title, output_path):
    image_width = 560
    gap = 22
    margin = 22
    title_height = 82
    label_height = 38
    height = title_height + label_height + image_width + margin
    width = margin * 2 + len(items) * image_width + (len(items) - 1) * gap
    canvas = Image.new("RGB", (width, height), (18, 22, 25))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(26, bold=True)
    label_font = load_font(18, bold=True)
    draw.text(
        (margin, 18),
        title,
        font=title_font,
        fill=(245, 248, 250),
    )
    for index, (label, image_path) in enumerate(items):
        x = margin + index * (image_width + gap)
        draw.text(
            (x, title_height),
            label,
            font=label_font,
            fill=(230, 235, 240),
        )
        image = Image.open(image_path).resize(
            (image_width, image_width),
            resample=Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (x, title_height + label_height))
        draw.rectangle(
            (
                x,
                title_height + label_height,
                x + image_width - 1,
                title_height + label_height + image_width - 1,
            ),
            outline=(100, 110, 118),
            width=2,
        )
    canvas.save(output_path)


def main():
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    TOP5_DIR.mkdir(parents=True, exist_ok=True)
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(SOURCE_TIF) as source:
        rgb = stretch_rgb(source.read([1, 2, 3]).astype(np.float32))

    png_by_name = {}
    for scenario, source_tif in SCENARIOS:
        if not source_tif.exists():
            raise FileNotFoundError(source_tif)
        output_tif = SEG_DIR / f"{scenario}.tif"
        shutil.copy2(source_tif, output_tif)
        with rasterio.open(output_tif) as source:
            labels = source.read(1)
        output_png = SEG_DIR / f"{scenario}.png"
        segmentation_png(labels).save(output_png)
        png_by_name[scenario] = output_png
        make_top5_png(
            labels,
            rgb,
            scenario,
            TOP5_DIR / f"{scenario}.png",
        )
        print(f"Built: {scenario}")

    comparison_sheet(
        [
            ("置信度0.20 / 稳定度0.70", png_by_name["置信度0.20_稳定度0.70"]),
            ("置信度0.30 / 稳定度0.70", png_by_name["置信度0.30_稳定度0.70"]),
            ("置信度0.50 / 稳定度0.70", png_by_name["置信度0.50_稳定度0.70"]),
        ],
        "固定稳定度0.70：比较不同置信度",
        COMPARE_DIR / "固定稳定度0.70_置信度对比.png",
    )
    comparison_sheet(
        [
            ("置信度0.30 / 稳定度0.50", png_by_name["置信度0.30_稳定度0.50"]),
            ("置信度0.30 / 稳定度0.70", png_by_name["置信度0.30_稳定度0.70"]),
            ("置信度0.30 / 稳定度0.80", png_by_name["置信度0.30_稳定度0.80"]),
        ],
        "固定置信度0.30：比较不同稳定度",
        COMPARE_DIR / "固定置信度0.30_稳定度对比.png",
    )
    comparison_sheet(
        [
            ("置信度0.50 / 稳定度0.70", png_by_name["置信度0.50_稳定度0.70"]),
            ("置信度0.80 / 稳定度0.90", png_by_name["置信度0.80_稳定度0.90"]),
            ("置信度0.90 / 稳定度0.95", png_by_name["置信度0.90_稳定度0.95"]),
        ],
        "高置信度与高稳定度阈值比较",
        COMPARE_DIR / "高阈值参数对比.png",
    )
    comparison_sheet(
        [
            ("置信度0.50 / 稳定度0.70", png_by_name["置信度0.50_稳定度0.70"]),
            ("置信度0.30 / 稳定度0.50", png_by_name["置信度0.30_稳定度0.50"]),
            ("置信度0.20 / 稳定度0.40", png_by_name["置信度0.20_稳定度0.40"]),
        ],
        "低稳定度参数比较",
        COMPARE_DIR / "低稳定度参数对比.png",
    )

    (FINAL / "说明.md").write_text(
        """# AMG 参数实验

测试瓦片：`tile_r007_c005`

所有结果均使用 `crop_n_layers=2`，未做最大掩膜面积删除，仅保存最终 TIF 及分析图。

## 目录

- `01_分割结果与PNG`：9 组参数的 TIF 和分割着色 PNG
- `02_前五掩膜示意图`：每组参数面积最大的前 5 个掩膜，遥感影像背景下 70% 透明
- `03_主题对比图`：固定置信度、固定稳定度、高阈值、低稳定度四组对比

## 说明

- `置信度0.30_稳定度0.80` 与 `置信度0.20_稳定度0.80` 输出相同
- `置信度0.30_稳定度0.70` 与 `置信度0.20_稳定度0.70` 输出相同
- 当前更平衡的设置是 `置信度0.30_稳定度0.70`
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
