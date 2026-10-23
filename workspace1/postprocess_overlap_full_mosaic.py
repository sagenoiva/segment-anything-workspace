#!/usr/bin/env python
"""Mask overlap-SAM predictions to source data and rebuild previews."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw

from predict_total_unlabeled_tiles import (
    CLASS_COLORS,
    class_rgb,
    load_font,
    overlay_rgb,
    stretch_rgb,
)


DEFAULT_ROOT = Path(r"workspace34_full_overlap_prediction")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=r"F:\桌面\数据\源数据\band4_10m.tif",
    )
    parser.add_argument(
        "--prediction-dir",
        default=str(DEFAULT_ROOT / "full_prediction"),
    )
    parser.add_argument(
        "--class-values",
        default="1,2,3,4,5,7,8,9,10,11,12,13",
    )
    parser.add_argument("--alpha", type=float, default=0.60)
    return parser.parse_args()


def write_raster(path, array, profile):
    target_profile = profile.copy()
    target_profile.update(
        driver="GTiff",
        count=1,
        dtype=array.dtype.name,
        nodata=0,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(path, "w", **target_profile) as destination:
        destination.write(array, 1)


def boundary_mismatch(classes, valid, axis, positions):
    total = 0
    mismatch = 0
    for position in positions:
        if axis == "vertical":
            if position <= 0 or position >= classes.shape[1]:
                continue
            first = classes[:, position - 1]
            second = classes[:, position]
            mask = (
                valid[:, position - 1]
                & valid[:, position]
                & (first > 0)
                & (second > 0)
            )
        else:
            if position <= 0 or position >= classes.shape[0]:
                continue
            first = classes[position - 1, :]
            second = classes[position, :]
            mask = (
                valid[position - 1, :]
                & valid[position, :]
                & (first > 0)
                & (second > 0)
            )
        total += int(mask.sum())
        mismatch += int((first[mask] != second[mask]).sum())
    return {
        "compared_pixels": total,
        "mismatch_pixels": mismatch,
        "mismatch_ratio": (
            float(mismatch / total) if total else 0.0
        ),
    }


def main():
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    class_values = [
        int(value)
        for value in args.class_values.split(",")
        if value.strip()
    ]
    with rasterio.open(args.source) as source:
        profile = source.profile.copy()
        valid = np.any(source.read([1, 2, 3]) != 0, axis=0)
        preview_height = 1900
        preview_width = int(
            round(preview_height * source.width / source.height)
        )
        rgb = source.read(
            [1, 2, 3],
            out_shape=(3, preview_height, preview_width),
            resampling=rasterio.enums.Resampling.bilinear,
        )
    with rasterio.open(
        prediction_dir / "full_predicted_classes.tif"
    ) as source:
        classes = source.read(1)
    with rasterio.open(
        prediction_dir / "full_confidence.tif"
    ) as source:
        confidence = source.read(1)
    with rasterio.open(
        prediction_dir / "full_instance_ids.tif"
    ) as source:
        instances = source.read(1)
    classes = classes.copy()
    confidence = confidence.copy()
    instances = instances.copy()
    classes[~valid] = 0
    confidence[~valid] = 0
    instances[~valid] = 0
    write_raster(
        prediction_dir / "full_predicted_classes_masked.tif",
        classes,
        profile,
    )
    write_raster(
        prediction_dir / "full_confidence_masked.tif",
        confidence,
        profile,
    )
    write_raster(
        prediction_dir / "full_instance_ids_masked.tif",
        instances,
        profile,
    )
    write_raster(
        prediction_dir / "valid_data_mask.tif",
        (valid.astype(np.uint8) * 255),
        profile,
    )

    class_counts = {
        str(value): int((classes == value).sum())
        for value in class_values
    }
    with (prediction_dir / "class_pixel_counts_masked.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "pixels"])
        for value in class_values:
            writer.writerow([value, class_counts[str(value)]])

    vertical_boundaries = list(range(512, classes.shape[1], 512))
    horizontal_boundaries = list(range(512, classes.shape[0], 512))
    seam_metrics = {
        "vertical": boundary_mismatch(
            classes,
            valid,
            "vertical",
            vertical_boundaries,
        ),
        "horizontal": boundary_mismatch(
            classes,
            valid,
            "horizontal",
            horizontal_boundaries,
        ),
    }

    rgb = stretch_rgb(rgb)
    preview_valid = np.asarray(
        Image.fromarray(valid.astype(np.uint8) * 255).resize(
            (preview_width, preview_height),
            Image.Resampling.NEAREST,
        )
    ) > 0
    preview_classes = np.asarray(
        Image.fromarray(classes.astype(np.int32)).resize(
            (preview_width, preview_height),
            Image.Resampling.NEAREST,
        ),
        dtype=np.int16,
    )
    active = (preview_classes > 0) & preview_valid
    class_image = class_rgb(preview_classes, active)
    class_image[~preview_valid] = (0, 0, 0)
    overlay = overlay_rgb(rgb, preview_classes, active, args.alpha)
    overlay[~preview_valid] = (0, 0, 0)
    Image.fromarray(class_image).save(
        prediction_dir / "full_class_map_masked.png"
    )
    Image.fromarray(overlay).save(
        prediction_dir / "full_overlay_60pct_masked.png"
    )

    margin = 20
    gap = 14
    header = 72
    panel_width = 650
    panel_height = int(panel_width * preview_height / preview_width)
    legend_height = 84
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * 3 + gap * 2,
            header + panel_height + legend_height,
        ),
        (247, 248, 250),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 16),
        "全图重叠 SAM + 12 类 SLCA 预测",
        font=load_font(28, bold=True),
        fill=(26, 31, 36),
    )
    panels = [rgb, class_image, overlay]
    labels = ["原图像", "预测类别", "预测叠加 60%"]
    for index, (label, panel) in enumerate(zip(labels, panels)):
        x = margin + index * (panel_width + gap)
        draw.text(
            (x, header - 29),
            label,
            font=load_font(20, bold=True),
            fill=(30, 36, 40),
        )
        image = Image.fromarray(panel).resize(
            (panel_width, panel_height),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (x, header))
    legend_y = header + panel_height + 12
    draw.text(
        (margin, legend_y),
        "类别",
        font=load_font(19, bold=True),
        fill=(30, 36, 40),
    )
    x = margin + 64
    for value in class_values:
        draw.rectangle(
            (x, legend_y + 2, x + 21, legend_y + 23),
            fill=CLASS_COLORS[value],
            outline=(55, 60, 65),
        )
        draw.text(
            (x + 27, legend_y + 1),
            str(value),
            font=load_font(15),
            fill=(35, 40, 45),
        )
        x += 70
    canvas.save(prediction_dir / "full_prediction_panel_masked.png")

    summary = {
        "valid_pixels": int(valid.sum()),
        "valid_fraction": float(valid.mean()),
        "coverage_val_pixels": int(((classes > 0) & valid).sum()),
        "coverage_fraction_of_valid": float(
            ((classes > 0) & valid).sum() / max(valid.sum(), 1)
        ),
        "mean_confidence_on_valid": float(
            confidence[valid].mean()
        ),
        "class_pixel_counts": class_counts,
        "seam_metrics": seam_metrics,
        "outputs": {
            "classes": "full_predicted_classes_masked.tif",
            "confidence": "full_confidence_masked.tif",
            "instances": "full_instance_ids_masked.tif",
            "valid_mask": "valid_data_mask.tif",
            "class_map": "full_class_map_masked.png",
            "overlay": "full_overlay_60pct_masked.png",
            "panel": "full_prediction_panel_masked.png",
        },
    }
    (prediction_dir / "postprocess_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
