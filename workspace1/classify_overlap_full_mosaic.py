#!/usr/bin/env python
"""Classify overlapping SAM windows and assemble a full-scene mosaic."""

import argparse
import csv
import json
import os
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
from predict_total_unlabeled_tiles import (
    CLASS_COLORS,
    class_rgb,
    load_font,
    overlay_rgb,
    stretch_rgb,
)
from segment_anything import sam_model_registry
from train_field2_mlp import Standardizer
from train_field2_sam_multilevel_slca import (
    SAM_SOURCE_NAMES,
    SLCAMultiLevelFusion,
)


DEFAULT_ROOT = Path(r"workspace34_full_overlap_prediction")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_ROOT / "overlap_windows" / "manifest.json"),
    )
    parser.add_argument(
        "--tile-dir",
        default=str(DEFAULT_ROOT / "overlap_windows" / "images"),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=str(DEFAULT_ROOT / "overlap_mask"),
    )
    parser.add_argument(
        "--source",
        default=r"F:\桌面\数据\源数据\band4_10m.tif",
    )
    parser.add_argument(
        "--hyperspectral",
        default=r"F:\桌面\数据\源数据\band72_38m.tif",
    )
    parser.add_argument("--hyperspectral-crs", default="EPSG:4547")
    parser.add_argument(
        "--model",
        default=(
            r"workspace33_clean_12class"
            r"\model\slca_multilevel_911.pt"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "full_prediction"),
    )
    parser.add_argument("--device", default="cuda")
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


def mask_centroid(mask):
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    return float(rows.mean()), float(cols.mean())


def main():
    args = parse_args()
    manifest = json.loads(
        Path(args.manifest).read_text(encoding="utf-8")
    )
    tile_records = {
        item["name"]: item for item in manifest["tiles"]
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    height, width = manifest["source_size"]
    owner_class = np.zeros((height, width), dtype=np.int16)
    owner_confidence = np.zeros((height, width), dtype=np.float32)
    owner_instance = np.zeros((height, width), dtype=np.int32)
    core_class = np.zeros((height, width), dtype=np.int16)
    core_confidence = np.zeros((height, width), dtype=np.float32)
    source_profile = None
    source_rgb_shape = None
    next_instance_id = 1
    probability_rows = []
    processed_tiles = 0
    processed_masks = 0
    owned_masks = 0

    segmentation_paths = sorted(
        Path(args.segmentation_dir).glob("*_segmentation.tif")
    )
    with rasterio.open(args.source) as source:
        source_profile = source.profile.copy()
    with rasterio.open(args.hyperspectral) as hyperspectral:
        for segmentation_path in segmentation_paths:
            tile_name = segmentation_path.stem[
                : -len("_segmentation")
            ]
            record = tile_records[tile_name]
            window_x = int(record["window_x"])
            window_y = int(record["window_y"])
            window_width = int(record["window_width"])
            window_height = int(record["window_height"])
            core_x = int(record["core_offset_x"])
            core_y = int(record["core_offset_y"])
            core_width = int(record["core_width"])
            core_height = int(record["core_height"])
            with rasterio.open(segmentation_path) as segmentation_source:
                segmentation = segmentation_source.read(1)
            mask_ids = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            if not mask_ids:
                continue
            tile_path = Path(args.tile_dir) / f"{tile_name}.tif"
            image, image_crs, image_transform, image_h, image_w = (
                read_sam_rgb(tile_path)
            )
            if (image_h, image_w) != segmentation.shape:
                raise ValueError(f"{tile_name}: image/segmentation mismatch")
            if (
                window_width != image_w
                or window_height != image_h
            ):
                raise ValueError(f"{tile_name}: manifest/window mismatch")
            with rasterio.open(segmentation_path) as source:
                bounds = tuple(source.bounds)
            hsi_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                bounds,
                image_crs,
                image_transform,
                image_h,
                image_w,
                "bilinear",
            )
            hsi_valid = np.any(hsi_tile != 0, axis=0)
            level_maps = encode_sam_levels(encoder, image)

            features = []
            masks = []
            owner_flags = []
            for mask_id in mask_ids:
                mask = segmentation == mask_id
                centroid = mask_centroid(mask)
                if centroid is None:
                    continue
                center_row, center_col = centroid
                owned = (
                    core_y <= center_row < core_y + core_height
                    and core_x <= center_col < core_x + core_width
                )
                features.append(
                    make_mask_record(
                        level_maps,
                        mask,
                        hsi_tile,
                        hsi_valid,
                    )
                )
                masks.append(mask)
                owner_flags.append(owned)
            if not features:
                continue
            x = np.clip(
                standardizer.transform(
                    np.stack(features).astype(np.float32)
                ),
                -8.0,
                8.0,
            ).astype(np.float32)
            probabilities = []
            attentions = []
            with torch.no_grad():
                for start in range(0, len(x), 256):
                    logits, attention = model(
                        torch.from_numpy(x[start : start + 256]).to(device)
                    )
                    probabilities.append(
                        torch.softmax(logits, dim=1).cpu().numpy()
                    )
                    attentions.append(attention.cpu().numpy())
            probabilities = np.concatenate(probabilities)
            attentions = np.concatenate(attentions)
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

            window_core_class = np.zeros(
                (core_height, core_width),
                dtype=np.int16,
            )
            window_core_confidence = np.zeros(
                (core_height, core_width),
                dtype=np.float32,
            )
            for index, mask in enumerate(masks):
                category = int(predicted_categories[index])
                score = float(confidence[index])
                local_core = mask[
                    core_y : core_y + core_height,
                    core_x : core_x + core_width,
                ]
                update = local_core & (
                    score > window_core_confidence
                )
                if update.any():
                    window_core_class[update] = category
                    window_core_confidence[update] = score
                if not owner_flags[index]:
                    continue
                global_y0 = window_y
                global_x0 = window_x
                local_y0 = window_y
                local_x0 = window_x
                global_y1 = min(height, local_y0 + image_h)
                global_x1 = min(width, local_x0 + image_w)
                crop_h = global_y1 - global_y0
                crop_w = global_x1 - global_x0
                global_mask = mask[:crop_h, :crop_w]
                current_conf = owner_confidence[
                    global_y0:global_y1,
                    global_x0:global_x1,
                ]
                update = global_mask & (score > current_conf)
                if update.any():
                    owner_class[
                        global_y0:global_y1,
                        global_x0:global_x1,
                    ][update] = category
                    current_conf[update] = score
                    owner_instance[
                        global_y0:global_y1,
                        global_x0:global_x1,
                    ][update] = next_instance_id
                if update.any():
                    owned_masks += 1
                    next_instance_id += 1
                probability_rows.append(
                    [
                        tile_name,
                        int(mask_ids[index]),
                        category,
                        score,
                        int(owner_flags[index]),
                        int(update.sum()),
                        *[float(value) for value in probabilities[index]],
                        *[float(value) for value in attentions[index]],
                    ]
                )
            core_start_y = window_y + core_y
            core_start_x = window_x + core_x
            core_slice = (
                slice(core_start_y, core_start_y + core_height),
                slice(core_start_x, core_start_x + core_width),
            )
            current_core_conf = core_confidence[core_slice]
            update_core = (
                window_core_confidence > current_core_conf
            )
            if update_core.any():
                core_class[core_slice][update_core] = (
                    window_core_class[update_core]
                )
                current_core_conf[update_core] = (
                    window_core_confidence[update_core]
                )
            processed_tiles += 1
            processed_masks += len(masks)
            print(
                f"{tile_name}: masks={len(masks)} "
                f"owned={sum(owner_flags)}",
                flush=True,
            )
            del image, hsi_tile, hsi_valid, level_maps
            torch.cuda.empty_cache()

    final_class = owner_class.copy()
    fill = final_class == 0
    final_class[fill] = core_class[fill]
    final_confidence = owner_confidence.copy()
    fill = final_confidence == 0
    final_confidence[fill] = core_confidence[fill]

    write_raster(
        out_dir / "full_predicted_classes.tif",
        final_class,
        source_profile,
    )
    write_raster(
        out_dir / "full_confidence.tif",
        final_confidence,
        source_profile,
    )
    write_raster(
        out_dir / "full_instance_ids.tif",
        owner_instance,
        source_profile,
    )
    coverage = final_class > 0
    class_pixel_counts = {
        str(value): int((final_class == value).sum())
        for value in class_values
    }
    with (out_dir / "class_pixel_counts.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "pixels"])
        for value in class_values:
            writer.writerow([value, class_pixel_counts[str(value)]])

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
                "owner",
                "written_pixels",
                *[f"prob_{value}" for value in class_values],
                *[f"attention_{name}" for name in SAM_SOURCE_NAMES],
            ]
        )
        writer.writerows(probability_rows)

    # Render the full map at a practical preview size.
    preview_height = 1900
    preview_width = int(
        round(preview_height * width / height)
    )
    with rasterio.open(args.source) as source:
        rgb = source.read(
            [1, 2, 3],
            out_shape=(3, preview_height, preview_width),
            resampling=rasterio.enums.Resampling.bilinear,
        )
    rgb = stretch_rgb(rgb)
    preview_class = np.asarray(
        Image.fromarray(final_class.astype(np.int32)).resize(
            (preview_width, preview_height),
            Image.Resampling.NEAREST,
        ),
        dtype=np.int16,
    )
    active = preview_class > 0
    class_image = class_rgb(preview_class, active)
    overlay = overlay_rgb(rgb, preview_class, active, args.alpha)
    Image.fromarray(class_image).save(out_dir / "full_class_map.png")
    Image.fromarray(overlay).save(out_dir / "full_overlay_60pct.png")

    margin = 20
    gap = 14
    header = 70
    legend_height = 82
    panel_width = 650
    panel_height = int(
        panel_width * preview_height / preview_width
    )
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
        color = CLASS_COLORS[value]
        draw.rectangle(
            (x, legend_y + 2, x + 21, legend_y + 23),
            fill=color,
            outline=(55, 60, 65),
        )
        draw.text(
            (x + 27, legend_y + 1),
            str(value),
            font=load_font(15),
            fill=(35, 40, 45),
        )
        x += 70
    canvas.save(out_dir / "full_prediction_panel.png")

    summary = {
        "model": str(Path(args.model).resolve()),
        "segmentation_dir": str(
            Path(args.segmentation_dir).resolve()
        ),
        "processed_tiles": processed_tiles,
        "processed_masks": processed_masks,
        "written_owned_masks": owned_masks,
        "class_values": class_values,
        "coverage_pixels": int(coverage.sum()),
        "coverage_fraction": float(
            coverage.sum() / coverage.size
        ),
        "class_pixel_counts": class_pixel_counts,
        "mean_confidence_in_coverage": float(
            final_confidence[coverage].mean()
        ),
        "outputs": {
            "classes": "full_predicted_classes.tif",
            "confidence": "full_confidence.tif",
            "instances": "full_instance_ids.tif",
            "overlay": "full_overlay_60pct.png",
            "panel": "full_prediction_panel.png",
            "mask_probabilities": "mask_probabilities.csv",
        },
    }
    (out_dir / "prediction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
