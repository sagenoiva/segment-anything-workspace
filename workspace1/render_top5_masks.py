#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Report and visualize the five largest masks for threshold experiments."""

import csv
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion


SOURCE_TIF = Path(r"output\band4_10m\tile_r007_c005.tif")
OUT_DIR = Path(r"workspace7\AMG_threshold_rerun\top5")

SCENARIOS = [
    (
        "iou05_stab07",
        "IoU 0.5 / Stability 0.7",
        Path(
            r"workspace7\AMG_threshold_rerun"
            r"\baseline_05_07\tile_r007_c005_segmentation.tif"
        ),
    ),
    (
        "iou03_stab05",
        "IoU 0.3 / Stability 0.5",
        Path(
            r"workspace7\AMG_threshold_rerun"
            r"\low_03_05\tile_r007_c005_segmentation.tif"
        ),
    ),
    (
        "iou02_stab04",
        "IoU 0.2 / Stability 0.4",
        Path(
            r"workspace7\AMG_threshold_rerun"
            r"\low_02_04\tile_r007_c005_segmentation.tif"
        ),
    ),
]

COLORS = [
    (245, 45, 38),
    (255, 145, 20),
    (250, 225, 25),
    (0, 220, 225),
    (215, 55, 220),
]


def load_font(size, bold=False):
    names = ["seguisb.ttf", "segoeuib.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(SOURCE_TIF) as source:
        image = source.read([1, 2, 3]).astype(np.float32)
    rgb = stretch_rgb(image)

    title_font = load_font(25, bold=True)
    text_font = load_font(16)
    small_font = load_font(14)
    rows = []

    for scenario_id, title, seg_path in SCENARIOS:
        with rasterio.open(seg_path) as source:
            labels = source.read(1)

        values, counts = np.unique(labels[labels >= 0], return_counts=True)
        order = np.argsort(counts)[::-1][:5]
        top_values = values[order]
        top_counts = counts[order]
        total_pixels = labels.size

        overlay = rgb.copy()
        legend_records = []
        for rank, (mask_id, area) in enumerate(
            zip(top_values, top_counts),
            start=1,
        ):
            mask = labels == int(mask_id)
            color = np.asarray(COLORS[rank - 1], dtype=np.float32)
            overlay[mask] = (
                0.42 * overlay[mask].astype(np.float32) + 0.58 * color
            ).astype(np.uint8)
            edge = mask & (~binary_erosion(mask))
            overlay[edge] = np.asarray(COLORS[rank - 1], dtype=np.uint8)

            ys, xs = np.where(mask)
            bbox = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
            )
            pct = 100.0 * int(area) / total_pixels
            legend_records.append((rank, int(mask_id), int(area), pct, bbox))
            rows.append(
                [
                    scenario_id,
                    rank,
                    int(mask_id),
                    int(area),
                    round(pct, 4),
                    bbox[0],
                    bbox[1],
                    bbox[2],
                    bbox[3],
                ]
            )

        panel = 620
        margin = 24
        canvas_width = margin * 2 + panel + 360
        canvas_height = panel + 116
        canvas = Image.new(
            "RGB",
            (canvas_width, canvas_height),
            (18, 22, 25),
        )
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (margin, 18),
            f"Top 5 masks - {title}",
            font=title_font,
            fill=(245, 248, 250),
        )
        image_panel = Image.fromarray(overlay).resize(
            (panel, panel),
            resample=Image.Resampling.LANCZOS,
        )
        canvas.paste(image_panel, (margin, 72))
        draw.rectangle(
            (margin, 72, margin + panel - 1, 72 + panel - 1),
            outline=(100, 110, 118),
            width=2,
        )

        legend_x = margin + panel + 24
        legend_y = 82
        draw.text(
            (legend_x, legend_y),
            "Rank  Mask ID   Area %   BBox",
            font=text_font,
            fill=(230, 235, 240),
        )
        legend_y += 34
        for rank, mask_id, area, pct, bbox in legend_records:
            draw.rectangle(
                (legend_x, legend_y, legend_x + 22, legend_y + 22),
                fill=COLORS[rank - 1],
            )
            draw.text(
                (legend_x + 34, legend_y),
                f"{rank}       {mask_id:<8} {pct:6.2f}%",
                font=text_font,
                fill=(235, 240, 243),
            )
            draw.text(
                (legend_x + 34, legend_y + 22),
                f"bbox {bbox}",
                font=small_font,
                fill=(170, 180, 188),
            )
            legend_y += 54

        top5_sum = sum(item[3] for item in legend_records)
        draw.text(
            (legend_x, legend_y + 12),
            f"Top-5 total: {top5_sum:.2f}%",
            font=text_font,
            fill=(245, 248, 250),
        )
        output_path = OUT_DIR / f"top5_{scenario_id}.png"
        canvas.save(output_path)
        print(f"Saved: {output_path}")

    with (OUT_DIR / "top5_mask_stats.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "rank",
                "mask_id",
                "area_px",
                "area_pct",
                "bbox_xmin",
                "bbox_ymin",
                "bbox_xmax",
                "bbox_ymax",
            ]
        )
        writer.writerows(rows)
    print(f"Saved: {OUT_DIR / 'top5_mask_stats.csv'}")


if __name__ == "__main__":
    main()
