#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build multi-level SAM + hyperspectral features for the total GT set."""

import argparse
import json
import os
from collections import Counter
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
from rasterio.crs import CRS
from rasterio.features import rasterize

from build_field2_sam_multilevel_features import (
    SAM_CHECKPOINT,
    SAM_LEVELS,
    encode_sam_levels,
    level_dimensions,
    make_mask_record,
    read_sam_rgb,
)
from build_field2_unlabeled_mask_features import (
    warp_hyperspectral_to_tile,
)
from segment_anything import sam_model_registry


DEFAULT_ROOT = Path(r"workspace30_total_slca_hsi_911")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=str(DEFAULT_ROOT / "annotations" / "annotations.geojson"),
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
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out",
        default=str(DEFAULT_ROOT / "dataset" / "multilevel_features.npz"),
    )
    parser.add_argument("--max-tiles", type=int, default=0)
    return parser.parse_args()


def geometry_bounds(geometry):
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if (
                len(value) == 2
                and all(isinstance(item, (int, float)) for item in value)
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def load_annotations(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    annotations = []
    for feature in payload["features"]:
        properties = feature["properties"]
        annotations.append(
            {
                "annotation_id": int(properties["annotation_id"]),
                "category": int(properties["category"]),
                "geometry": feature["geometry"],
                "bounds": geometry_bounds(feature["geometry"]),
            }
        )
    if not annotations:
        raise ValueError("no annotations loaded")
    return payload, annotations


def dominant_label(
    annotation_pixels,
    annotation_to_category,
):
    labeled = annotation_pixels > 0
    labeled_count = int(labeled.sum())
    if labeled_count == 0:
        return None
    values, counts = np.unique(
        annotation_pixels[labeled],
        return_counts=True,
    )
    entries = []
    for annotation_value, pixel_count in zip(values, counts):
        annotation_id = int(annotation_value) - 1
        category = annotation_to_category.get(annotation_id)
        if category is None:
            continue
        entries.append((int(pixel_count), annotation_id, int(category)))
    if not entries:
        return None
    return max(entries)


def main():
    args = parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    annotation_payload, annotations = load_annotations(args.annotations)
    annotation_to_category = {
        item["annotation_id"]: item["category"]
        for item in annotations
    }
    class_values = sorted(
        {item["category"] for item in annotations}
    )
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    source_crs = CRS.from_user_input(args.hyperspectral_crs)
    segmentation_paths = sorted(
        Path(args.segmentation_dir).glob("*_segmentation.tif")
    )
    if args.max_tiles:
        segmentation_paths = segmentation_paths[: args.max_tiles]
    if not segmentation_paths:
        raise ValueError("no segmentation tiles found")

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CHECKPOINT))
    encoder = sam.image_encoder.to(device).eval()

    feature_rows = []
    soft_rows = []
    labels = []
    group_ids = []
    mask_ids = []
    tile_indices = []
    mask_areas = []
    coverage_values = []
    purity_values = []
    processed_tile_names = []
    skipped = Counter()
    tile_summaries = {}
    level_dims = None

    with rasterio.open(args.hyperspectral) as hyperspectral:
        for tile_index, segmentation_path in enumerate(segmentation_paths):
            tile_name = segmentation_path.stem[
                : -len("_segmentation")
            ]
            tile_path = Path(args.tile_dir) / f"{tile_name}.tif"
            if not tile_path.exists():
                raise FileNotFoundError(tile_path)
            with rasterio.open(segmentation_path) as source:
                segmentation = source.read(1)
                segmentation_transform = source.transform
                segmentation_crs = source.crs
                segmentation_bounds = tuple(source.bounds)
                height = source.height
                width = source.width
            overlapping = [
                item
                for item in annotations
                if bounds_intersect(item["bounds"], segmentation_bounds)
            ]
            if not overlapping:
                skipped["tiles_without_annotations"] += 1
                continue
            image, image_crs, image_transform, image_height, image_width = (
                read_sam_rgb(tile_path)
            )
            if image_crs != segmentation_crs:
                raise ValueError(f"{tile_name}: CRS mismatch")
            if (image_height, image_width) != (height, width):
                raise ValueError(f"{tile_name}: shape mismatch")
            if image_transform != segmentation_transform:
                raise ValueError(f"{tile_name}: transform mismatch")

            annotation_map = rasterize(
                [
                    (
                        item["geometry"],
                        int(item["annotation_id"]) + 1,
                    )
                    for item in overlapping
                ],
                out_shape=(height, width),
                transform=segmentation_transform,
                fill=0,
                all_touched=False,
                dtype=np.uint32,
            )
            hsi_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                segmentation_bounds,
                segmentation_crs,
                segmentation_transform,
                height,
                width,
                "bilinear",
            )
            hsi_valid = np.any(hsi_tile != 0, axis=0)
            level_maps = encode_sam_levels(encoder, image)
            level_dims = level_dimensions(level_maps)
            accepted = 0
            annotation_values = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            for mask_id in annotation_values:
                mask = segmentation == mask_id
                area = int(mask.sum())
                if area == 0:
                    continue
                annotation_pixels = annotation_map[mask]
                labeled_count = int((annotation_pixels > 0).sum())
                if labeled_count == 0:
                    skipped["no_annotation_overlap"] += 1
                    continue
                coverage = labeled_count / area
                if coverage < args.min_coverage:
                    skipped["coverage_below_threshold"] += 1
                    continue
                dominant = dominant_label(
                    annotation_pixels,
                    annotation_to_category,
                )
                if dominant is None:
                    skipped["unknown_annotation"] += 1
                    continue
                pixel_count, annotation_id, category = dominant
                hsi_mask = mask & hsi_valid
                if not hsi_mask.any():
                    skipped["no_valid_hyperspectral_pixel"] += 1
                    continue

                counts = np.zeros(
                    len(class_values),
                    dtype=np.float64,
                )
                valid_values, valid_counts = np.unique(
                    annotation_pixels[annotation_pixels > 0],
                    return_counts=True,
                )
                for annotation_value, count in zip(
                    valid_values,
                    valid_counts,
                ):
                    current_category = annotation_to_category.get(
                        int(annotation_value) - 1
                    )
                    if current_category in class_to_index:
                        counts[class_to_index[current_category]] += int(
                            count
                        )
                if counts.sum() == 0:
                    skipped["unknown_annotation"] += 1
                    continue
                soft_label = counts / counts.sum()
                sampled_annotation_pixels = annotation_pixels
                single_annotation = np.unique(
                    sampled_annotation_pixels[
                        sampled_annotation_pixels > 0
                    ]
                ).size == 1
                purity = (
                    1.0
                    if single_annotation
                    else float(pixel_count / labeled_count)
                )
                feature_rows.append(
                    make_mask_record(
                        level_maps,
                        mask,
                        hsi_tile,
                        hsi_valid,
                    )
                )
                soft_rows.append(soft_label.astype(np.float32))
                labels.append(category)
                group_ids.append(annotation_id)
                mask_ids.append(mask_id)
                tile_indices.append(len(processed_tile_names))
                mask_areas.append(area)
                coverage_values.append(float(coverage))
                purity_values.append(purity)
                accepted += 1
            processed_tile_names.append(tile_name)
            tile_summaries[tile_name] = {
                "raw_masks": len(annotation_values),
                "overlapping_annotations": len(overlapping),
                "accepted_masks": accepted,
            }
            print(
                f"{tile_name}: annotations={len(overlapping)} "
                f"masks={len(annotation_values)} accepted={accepted}",
                flush=True,
            )
            del image, hsi_tile, hsi_valid, level_maps
            torch.cuda.empty_cache()

    if not feature_rows:
        raise ValueError("no labeled masks passed the filters")
    features = np.stack(feature_rows).astype(np.float32)
    soft_labels = np.stack(soft_rows).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    group_ids = np.asarray(group_ids, dtype=np.int32)
    mask_ids = np.asarray(mask_ids, dtype=np.int32)
    tile_indices = np.asarray(tile_indices, dtype=np.int16)
    tile_names = np.asarray(processed_tile_names, dtype="U32")
    mask_areas = np.asarray(mask_areas, dtype=np.int32)
    coverage_values = np.asarray(coverage_values, dtype=np.float32)
    purity_values = np.asarray(purity_values, dtype=np.float32)
    np.savez_compressed(
        output,
        features=features,
        labels=labels,
        group_ids=group_ids,
        mask_ids=mask_ids,
        tile_indices=tile_indices,
        tile_names=tile_names,
        soft_labels=soft_labels,
        class_values=np.asarray(class_values, dtype=np.int16),
        mask_areas=mask_areas,
        coverage=coverage_values,
        purity=purity_values,
    )
    summary = {
        "annotations": str(Path(args.annotations).resolve()),
        "annotation_features": int(len(annotations)),
        "segmentation_dir": str(
            Path(args.segmentation_dir).resolve()
        ),
        "tile_count_considered": int(len(segmentation_paths)),
        "tile_count_processed": int(len(processed_tile_names)),
        "samples": int(features.shape[0]),
        "groups": int(np.unique(group_ids).size),
        "feature_dim": int(features.shape[1]),
        "sam_levels": list(SAM_LEVELS),
        "pooling": "mask-weighted mean + max",
        "level_dims": level_dims,
        "class_values": class_values,
        "class_counts": {
            str(value): int((labels == value).sum())
            for value in class_values
        },
        "min_coverage": float(args.min_coverage),
        "skipped": dict(sorted(skipped.items())),
        "tile_summaries": tile_summaries,
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
