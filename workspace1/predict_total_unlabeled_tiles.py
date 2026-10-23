#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict selected unlabeled tiles with the total GT SLCA model."""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

_PROJ_DATA = (
    Path(__file__).resolve().parents[1]
    / ".venv"
    / "Lib"
    / "site-packages"
    / "rasterio"
    / "proj_data"
)
if _PROJ_DATA.exists():
    os.environ["PROJ_LIB"] = str(_PROJ_DATA)
    os.environ["PROJ_DATA"] = str(_PROJ_DATA)

import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from rasterio.crs import CRS

from build_field2_sam_multilevel_features import (
    SAM_CHECKPOINT,
    encode_sam_levels,
    make_mask_record,
    read_sam_rgb,
)
from build_field2_unlabeled_mask_features import (
    warp_hyperspectral_to_tile,
)
from segment_anything import sam_model_registry
from train_field2_mlp import Standardizer
from train_field2_sam_multilevel_slca import (
    SAM_SOURCE_NAMES,
    SLCAMultiLevelFusion,
)


DEFAULT_ROOT = Path(r"workspace30_total_slca_hsi_911")
DEFAULT_TILES = [
    "tile_r001_c003",
    "tile_r002_c002",
    "tile_r004_c002",
    "tile_r005_c002",
    "tile_r006_c003",
    "tile_r008_c002",
    "tile_r009_c003",
    "tile_r010_c004",
    "tile_r011_c007",
]
CLASS_COLORS = {
    1: (231, 76, 60),
    2: (243, 156, 18),
    3: (241, 196, 15),
    4: (46, 204, 113),
    5: (26, 188, 156),
    6: (52, 152, 219),
    7: (155, 89, 182),
    8: (230, 126, 34),
    9: (52, 73, 94),
    10: (142, 68, 173),
    11: (0, 184, 148),
    12: (233, 30, 99),
    13: (124, 179, 66),
}
CLASS_VALUES = sorted(CLASS_COLORS)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tiles",
        default=",".join(DEFAULT_TILES),
        help="Comma-separated tile names.",
    )
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_ROOT / "model" / "slca_multilevel_911.pt"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "unlabeled_prediction"),
    )
    parser.add_argument("--alpha", type=float, default=0.60)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_font(size, bold=False):
    from PIL import ImageFont

    names = (
        ["msyhbd.ttc", "msyh.ttc"]
        if bold
        else ["msyh.ttc", "simhei.ttf"]
    )
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def stretch_rgb(data):
    values = data.astype(np.float32)
    low = np.percentile(values, 2, axis=(1, 2), keepdims=True)
    high = np.percentile(values, 98, axis=(1, 2), keepdims=True)
    values = (values - low) / np.maximum(high - low, 1e-6)
    return (
        np.clip(values, 0, 1) * 255
    ).astype(np.uint8).transpose(1, 2, 0)


def class_rgb(classes, active_mask):
    output = np.full((*classes.shape, 3), (238, 241, 244), dtype=np.uint8)
    for class_value, color in CLASS_COLORS.items():
        output[active_mask & (classes == class_value)] = color
    return output


def overlay_rgb(rgb, classes, active_mask, alpha):
    output = rgb.astype(np.float32).copy()
    for class_value, color in CLASS_COLORS.items():
        mask = active_mask & (classes == class_value)
        output[mask] = (
            output[mask] * (1.0 - alpha)
            + np.asarray(color, dtype=np.float32) * alpha
        )
    return np.clip(output, 0, 255).astype(np.uint8)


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


def confidence_rgb(confidence, active):
    output = np.full((*confidence.shape, 3), (238, 241, 244), dtype=np.uint8)
    values = np.clip(confidence, 0.0, 1.0)
    red = np.clip(2.0 * (1.0 - values), 0.0, 1.0)
    green = np.clip(2.0 * values, 0.0, 1.0)
    blue = np.zeros_like(values)
    color = np.stack([red, green, blue], axis=-1)
    output[active] = (
        color[active] * 255.0
    ).astype(np.uint8)
    return output


def render_tile_panel(
    tile_name,
    rgb,
    prediction_rgb,
    overlay,
    confidence_image,
    mask_count,
    mean_confidence,
    class_values,
    path,
):
    panels = [rgb, prediction_rgb, overlay, confidence_image]
    labels = ["原图像", "预测类别", "预测叠加 60%", "预测置信度"]
    margin = 20
    gap = 14
    header = 76
    footer = 76
    panel_width = 400
    panel_height = int(panel_width * rgb.shape[0] / rgb.shape[1])
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * 4 + gap * 3,
            header + panel_height + footer,
        ),
        (247, 248, 250),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, 18),
        (
            f"{tile_name} | AMG masks={mask_count} | "
            f"mean confidence={mean_confidence:.2%}"
        ),
        font=load_font(24, bold=True),
        fill=(26, 31, 36),
    )
    label_font = load_font(19, bold=True)
    for index, (label, panel) in enumerate(zip(labels, panels)):
        x = margin + index * (panel_width + gap)
        draw.text(
            (x, header - 28),
            label,
            font=label_font,
            fill=(32, 38, 43),
        )
        image = Image.fromarray(panel).resize(
            (panel_width, panel_height),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(image, (x, header))
        draw.rectangle(
            (
                x,
                header,
                x + panel_width - 1,
                header + panel_height - 1,
            ),
            outline=(125, 132, 138),
            width=2,
        )
    legend_y = header + panel_height + 12
    x = margin
    draw.text(
        (x, legend_y),
        "类别",
        font=label_font,
        fill=(32, 38, 43),
    )
    x += 62
    small_font = load_font(15)
    for class_value in class_values:
        color = CLASS_COLORS[class_value]
        draw.rectangle(
            (x, legend_y + 2, x + 19, legend_y + 21),
            fill=color,
            outline=(55, 60, 65),
        )
        draw.text(
            (x + 25, legend_y + 1),
            str(class_value),
            font=small_font,
            fill=(35, 40, 45),
        )
        x += 61
    draw.text(
        (margin, legend_y + 32),
        "置信度：红色低，黄色中等，绿色高",
        font=small_font,
        fill=(35, 40, 45),
    )
    canvas.save(path)


def build_overview(groups, output_path, class_values):
    card_width = 640
    card_height = 226
    gap = 14
    left = 92
    header = 70
    footer = 96
    columns = 3
    rows = len(groups)
    canvas = Image.new(
        "RGB",
        (
            left + columns * (card_width + gap) + gap,
            header + rows * (card_height + gap) + footer,
        ),
        (246, 247, 249),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 17),
        "未参与训练瓦片预测：北部、中部、南部",
        font=load_font(28, bold=True),
        fill=(24, 29, 33),
    )
    title_font = load_font(19, bold=True)
    small_font = load_font(15)
    for row, (band_name, records) in enumerate(groups.items()):
        y = header + row * (card_height + gap)
        draw.rounded_rectangle(
            (14, y, left - 14, y + card_height),
            radius=7,
            fill=(221, 228, 234),
        )
        draw.text(
            (25, y + card_height // 2 - 18),
            band_name,
            font=load_font(22, bold=True),
            fill=(42, 50, 56),
        )
        for col, record in enumerate(records):
            x = left + col * (card_width + gap)
            draw.rounded_rectangle(
                (x, y, x + card_width, y + card_height),
                radius=8,
                fill=(255, 255, 255),
                outline=(205, 210, 214),
            )
            draw.text(
                (x + 10, y + 7),
                (
                    f"{record['tile']} | masks={record['masks']} | "
                    f"confidence={record['mean_confidence']:.2%}"
                ),
                font=title_font,
                fill=(35, 41, 46),
            )
            previews = [
                record["rgb"],
                record["prediction_rgb"],
                record["overlay"],
            ]
            preview_width = 196
            preview_height = int(
                preview_width
                * previews[0].shape[0]
                / previews[0].shape[1]
            )
            for index, preview in enumerate(previews):
                px = x + 10 + index * 207
                py = y + 38
                image = Image.fromarray(preview).resize(
                    (preview_width, preview_height),
                    Image.Resampling.LANCZOS,
                )
                canvas.paste(image, (px, py))
    legend_y = header + rows * (card_height + gap) + 8
    x = left
    draw.text(
        (18, legend_y),
        "类别",
        font=load_font(19, bold=True),
        fill=(30, 36, 40),
    )
    for class_value in class_values:
        draw.rectangle(
            (x, legend_y + 2, x + 22, legend_y + 24),
            fill=CLASS_COLORS[class_value],
            outline=(50, 55, 60),
        )
        draw.text(
            (x + 27, legend_y + 2),
            str(class_value),
            font=small_font,
            fill=(35, 40, 45),
        )
        x += 72
    draw.text(
        (18, legend_y + 38),
        "每张卡片从左到右：原图、预测类别、60% 预测叠加",
        font=small_font,
        fill=(35, 40, 45),
    )
    canvas.save(output_path)


def main():
    args = parse_args()
    tile_names = [
        value.strip()
        for value in args.tiles.split(",")
        if value.strip()
    ]
    if len(tile_names) != 9:
        raise ValueError("this run expects exactly three tiles per band")
    out_dir = Path(args.out_dir)
    tile_out_dir = out_dir / "tiles"
    tile_out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        args.model,
        map_location="cpu",
        weights_only=False,
    )
    class_values = [
        int(value) for value in checkpoint["class_values"]
    ]
    model = SLCAMultiLevelFusion(
        source_dims=checkpoint["source_dims"],
        num_classes=checkpoint["num_classes"],
        token_dim=checkpoint["token_dim"],
        hsi_mode=checkpoint.get("hsi_mode", "separate"),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = Standardizer(
        checkpoint["standardizer_mean"],
        checkpoint["standardizer_scale"],
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    encoder = sam.image_encoder.to(device).eval()
    source_crs = CRS.from_user_input(args.hyperspectral_crs)

    all_probability_rows = []
    records = []
    with rasterio.open(args.hyperspectral) as hyperspectral:
        for tile_name in tile_names:
            image, image_crs, image_transform, height, width = read_sam_rgb(
                Path(args.tile_dir) / f"{tile_name}.tif"
            )
            segmentation_path = (
                Path(args.segmentation_dir)
                / f"{tile_name}_segmentation.tif"
            )
            with rasterio.open(segmentation_path) as source:
                segmentation = source.read(1)
                profile = source.profile.copy()
                if source.crs != image_crs:
                    raise ValueError(f"{tile_name}: CRS mismatch")
                if (source.height, source.width) != (height, width):
                    raise ValueError(f"{tile_name}: shape mismatch")
                if source.transform != image_transform:
                    raise ValueError(f"{tile_name}: transform mismatch")
                bounds = tuple(source.bounds)
            hsi_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                bounds,
                image_crs,
                image_transform,
                height,
                width,
                "bilinear",
            )
            hsi_valid = np.any(hsi_tile != 0, axis=0)
            level_maps = encode_sam_levels(encoder, image)
            mask_ids = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            features = np.stack(
                [
                    make_mask_record(
                        level_maps,
                        segmentation == mask_id,
                        hsi_tile,
                        hsi_valid,
                    )
                    for mask_id in mask_ids
                ]
            ).astype(np.float32)
            x = np.clip(
                standardizer.transform(features),
                -8.0,
                8.0,
            ).astype(np.float32)
            probabilities_all = []
            attention_all = []
            with torch.no_grad():
                for start in range(0, len(x), 256):
                    logits, attention = model(
                        torch.from_numpy(x[start : start + 256]).to(device)
                    )
                    probabilities_all.append(
                        torch.softmax(logits, dim=1).cpu().numpy()
                    )
                    attention_all.append(attention.cpu().numpy())
            probabilities = np.concatenate(probabilities_all)
            attention = np.concatenate(attention_all)
            predicted_indices = probabilities.argmax(axis=1)
            predicted_categories = np.asarray(
                [
                    class_values[int(index)]
                    for index in predicted_indices
                ],
                dtype=np.int16,
            )
            confidence = probabilities[
                np.arange(len(predicted_indices)),
                predicted_indices,
            ]

            prediction = np.zeros(segmentation.shape, dtype=np.int16)
            confidence_map = np.zeros(
                segmentation.shape,
                dtype=np.float32,
            )
            for index, mask_id in enumerate(mask_ids):
                mask = segmentation == mask_id
                prediction[mask] = int(predicted_categories[index])
                confidence_map[mask] = float(confidence[index])
            active = prediction > 0

            rgb = stretch_rgb(image.transpose(2, 0, 1))
            prediction_image = class_rgb(
                prediction,
                active,
            )
            overlay_image = overlay_rgb(
                rgb,
                prediction,
                active,
                args.alpha,
            )
            confidence_image = confidence_rgb(
                confidence_map,
                active,
            )
            prediction_path = (
                tile_out_dir / f"{tile_name}_predicted_classes.tif"
            )
            confidence_path = (
                tile_out_dir / f"{tile_name}_confidence.tif"
            )
            mask_path = tile_out_dir / f"{tile_name}_amg_mask.tif"
            write_raster(prediction_path, prediction, profile)
            write_raster(confidence_path, confidence_map, profile)
            write_raster(
                mask_path,
                (active.astype(np.uint8) * 255),
                profile,
            )
            panel_path = tile_out_dir / f"{tile_name}_prediction_panel.png"
            mean_confidence = float(confidence.mean())
            render_tile_panel(
                tile_name,
                rgb,
                prediction_image,
                overlay_image,
                confidence_image,
                len(mask_ids),
                mean_confidence,
                class_values,
                panel_path,
            )
            for index, mask_id in enumerate(mask_ids):
                all_probability_rows.append(
                    [
                        tile_name,
                        mask_id,
                        int(predicted_categories[index]),
                        float(confidence[index]),
                        *[float(value) for value in probabilities[index]],
                        *[float(value) for value in attention[index]],
                    ]
                )
            records.append(
                {
                    "tile": tile_name,
                    "masks": len(mask_ids),
                    "labeled_pixels": int(active.sum()),
                    "mean_confidence": mean_confidence,
                    "rgb": rgb,
                    "prediction_rgb": prediction_image,
                    "overlay": overlay_image,
                    "confidence_rgb": confidence_image,
                    "prediction_tif": str(
                        prediction_path.relative_to(out_dir)
                    ),
                    "confidence_tif": str(
                        confidence_path.relative_to(out_dir)
                    ),
                    "panel_png": str(panel_path.relative_to(out_dir)),
                    "class_counts": {
                        str(value): int((prediction == value).sum())
                        for value in class_values
                    },
                }
            )
            print(
                f"{tile_name}: masks={len(mask_ids)} "
                f"confidence={mean_confidence:.4f}",
                flush=True,
            )
            del hsi_tile, hsi_valid, level_maps
            torch.cuda.empty_cache()

    with (out_dir / "mask_probabilities.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "tile",
                "mask_id",
                "predicted_category",
                "confidence",
                *[f"prob_{value}" for value in class_values],
                *[f"attention_{name}" for name in SAM_SOURCE_NAMES],
            ]
        )
        writer.writerows(all_probability_rows)

    groups = {
        "北部": records[:3],
        "中部": records[3:6],
        "南部": records[6:9],
    }
    build_overview(
        groups,
        out_dir / "unlabeled_top_middle_bottom_overview.png",
        class_values,
    )
    predicted_pixels = Counter()
    predicted_masks = Counter()
    for record in records:
        for value, count in record["class_counts"].items():
            predicted_pixels[int(value)] += count
    for row in all_probability_rows:
        predicted_masks[int(row[2])] += 1
    summary = {
        "model": str(Path(args.model).resolve()),
        "selected_tiles": {
            "north": tile_names[:3],
            "middle": tile_names[3:6],
            "south": tile_names[6:],
        },
        "tile_count": len(records),
        "mask_count": int(sum(record["masks"] for record in records)),
        "predicted_pixels": int(
            sum(record["labeled_pixels"] for record in records)
        ),
        "mean_confidence": float(
            np.mean([record["mean_confidence"] for record in records])
        ),
        "predicted_mask_counts": {
            str(value): int(predicted_masks[value])
            for value in class_values
        },
        "predicted_pixel_counts": {
            str(value): int(predicted_pixels[value])
            for value in class_values
        },
        "tiles": records,
        "outputs": {
            "overview": "unlabeled_top_middle_bottom_overview.png",
            "tile_directory": "tiles",
            "mask_probabilities": "mask_probabilities.csv",
        },
    }
    serializable = json.loads(
        json.dumps(
            summary,
            ensure_ascii=False,
            default=lambda value: None,
        )
    )
    for record in serializable["tiles"]:
        for key in (
            "rgb",
            "prediction_rgb",
            "overlay",
            "confidence_rgb",
        ):
            record.pop(key, None)
    (out_dir / "prediction_summary.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(serializable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
