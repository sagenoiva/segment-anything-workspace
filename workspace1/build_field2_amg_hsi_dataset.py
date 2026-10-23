#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build field2 AMG samples with SAM and hyperspectral features."""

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
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds


DEFAULT_ANNOTATIONS = (
    r"workspace10-final\hsi_sam_masks_80_20\annotations.geojson"
)
DEFAULT_OUT_DIR = r"workspace10-final\hsi_sam_masks_80_20"
DEFAULT_HYPERSPECTRAL = r"F:\桌面\数据\源数据\band72_38m.tif"
SEGMENTATION_SUFFIX = "_segmentation.tif"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument(
        "--segmentation-dir",
        default=r"workspace10-final",
    )
    parser.add_argument("--hyperspectral", default=DEFAULT_HYPERSPECTRAL)
    parser.add_argument(
        "--hyperspectral-crs",
        default="EPSG:4547",
        help=(
            "CRS of the hyperspectral raster. Its TIFF currently stores a "
            "LOCAL_CS placeholder, while its PRJ name is CGCS2000 3-degree "
            "Gauss-Kruger CM 114E."
        ),
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--min-label-purity", type=float, default=0.8)
    parser.add_argument(
        "--resampling",
        choices=["nearest", "bilinear"],
        default="bilinear",
    )
    return parser.parse_args()


def geometry_bounds(geometry):
    if not geometry:
        return None
    xs = []
    ys = []

    def visit(value):
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and all(
                isinstance(item, (int, float)) for item in value
            ):
                xs.append(float(value[0]))
                ys.append(float(value[1]))
            else:
                for item in value:
                    visit(item)

    visit(geometry.get("coordinates", []))
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bounds_intersect(first, second):
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def pool_sam_features(feature_map, mask, cells_per_side=64):
    height, width = mask.shape
    if height % cells_per_side or width % cells_per_side:
        raise ValueError(
            f"SAM mask {mask.shape} is not divisible by {cells_per_side}"
        )
    block_h = height // cells_per_side
    block_w = width // cells_per_side
    coverage = mask.reshape(
        cells_per_side,
        block_h,
        cells_per_side,
        block_w,
    ).mean(axis=(1, 3), dtype=np.float32)
    active = coverage > 0
    if not active.any():
        return None
    rows, cols = np.nonzero(active)
    cell_features = feature_map[:, rows, cols].T
    weights = coverage[rows, cols]
    weights = weights / weights.sum()
    feature_mean = np.sum(cell_features * weights[:, None], axis=0)
    feature_max = cell_features.max(axis=0)
    return (
        feature_mean.astype(np.float32),
        feature_max.astype(np.float32),
        int(active.sum()),
    )


def source_window_for_tile(source, tile_bounds, tile_crs, source_crs):
    transformed = transform_bounds(
        tile_crs,
        source_crs,
        *tile_bounds,
        densify_pts=21,
    )
    raw = from_bounds(
        *transformed,
        transform=source.transform,
    ).round_offsets().round_lengths()
    col_start = max(0, int(np.floor(raw.col_off)) - 2)
    row_start = max(0, int(np.floor(raw.row_off)) - 2)
    col_end = min(
        source.width,
        int(np.ceil(raw.col_off + raw.width)) + 2,
    )
    row_end = min(
        source.height,
        int(np.ceil(raw.row_off + raw.height)) + 2,
    )
    if col_end <= col_start or row_end <= row_start:
        raise ValueError(f"hyperspectral tile outside source: {transformed}")
    return Window(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def warp_hyperspectral_to_tile(
    source,
    source_crs,
    tile_bounds,
    tile_crs,
    tile_transform,
    height,
    width,
    resampling,
):
    window = source_window_for_tile(
        source,
        tile_bounds,
        tile_crs,
        source_crs,
    )
    source_data = source.read(window=window)
    destination = np.zeros((source.count, height, width), dtype=np.float32)
    reproject(
        source=source_data,
        destination=destination,
        src_transform=source.window_transform(window),
        src_crs=source_crs,
        src_nodata=0,
        dst_transform=tile_transform,
        dst_crs=tile_crs,
        dst_nodata=0,
        resampling=(
            Resampling.bilinear
            if resampling == "bilinear"
            else Resampling.nearest
        ),
        num_threads=2,
    )
    return destination


def discover_tiles(tile_dir, segmentation_dir):
    tiles = []
    for segmentation_path in sorted(
        segmentation_dir.glob(f"*{SEGMENTATION_SUFFIX}")
    ):
        tile_name = segmentation_path.name[: -len(SEGMENTATION_SUFFIX)]
        tile_path = tile_dir / f"{tile_name}.tif"
        feature_path = segmentation_dir / f"{tile_name}_features.npy"
        if tile_path.exists() and feature_path.exists():
            tiles.append(
                {
                    "name": tile_name,
                    "tile_path": tile_path,
                    "segmentation_path": segmentation_path,
                    "feature_path": feature_path,
                }
            )
    if not tiles:
        raise ValueError("no AMG segmentation/feature/tile triplets found")
    return tiles


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labeled_segmentation_dir = out_dir / "labeled_segmentation"
    labeled_segmentation_dir.mkdir(parents=True, exist_ok=True)
    annotation_payload = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )
    annotation_features = annotation_payload["features"]
    tiles = discover_tiles(Path(args.tile_dir), Path(args.segmentation_dir))
    source_crs = CRS.from_user_input(args.hyperspectral_crs)

    annotations = []
    max_annotation_id = 0
    skipped_annotations = []
    for item in annotation_features:
        properties = item["properties"]
        annotation_id = int(properties["annotation_id"])
        bounds = geometry_bounds(item.get("geometry"))
        if bounds is None:
            skipped_annotations.append(
                {
                    "annotation_id": annotation_id,
                    "source": properties["source"],
                    "reason": "empty_geometry",
                }
            )
            continue
        annotations.append(
            {
                "annotation_id": annotation_id,
                "category": int(float(properties["category"])),
                "source": properties["source"],
                "geometry": item["geometry"],
                "bounds": bounds,
            }
        )
        max_annotation_id = max(max_annotation_id, annotation_id)

    annotation_id_to_index = {
        item["annotation_id"]: index for index, item in enumerate(annotations)
    }
    annotation_categories = np.asarray(
        [item["category"] for item in annotations],
        dtype=np.int16,
    )
    class_values_all = sorted(np.unique(annotation_categories).tolist())
    class_to_bincount_index = {
        class_value: index
        for index, class_value in enumerate(class_values_all)
    }
    source_names = sorted({item["source"] for item in annotations})
    source_to_index = {
        name: index for index, name in enumerate(source_names)
    }

    sam_mean_rows = []
    sam_max_rows = []
    hsi_mean_rows = []
    hsi_std_rows = []
    labels = []
    group_ids = []
    mask_ids = []
    tile_indices = []
    source_indices = []
    coverage_values = []
    purity_values = []
    mask_areas = []
    active_sam_cells = []
    hsi_pixel_counts = []
    samples = []
    tile_summaries = {}
    skipped_masks = Counter()

    with rasterio.open(args.hyperspectral) as hyperspectral:
        if hyperspectral.count != 72:
            raise ValueError(
                f"expected 72 hyperspectral bands, got {hyperspectral.count}"
            )
        for tile_index, tile in enumerate(tiles):
            tile_name = tile["name"]
            with rasterio.open(tile["segmentation_path"]) as segmentation_source:
                segmentation = segmentation_source.read(1)
                segmentation_transform = segmentation_source.transform
                segmentation_crs = segmentation_source.crs
                segmentation_bounds = tuple(segmentation_source.bounds)
                height = segmentation_source.height
                width = segmentation_source.width

            with rasterio.open(tile["tile_path"]) as image_source:
                if image_source.crs != segmentation_crs:
                    raise ValueError(
                        f"{tile_name}: image/segmentation CRS mismatch"
                    )
                if (image_source.height, image_source.width) != (
                    height,
                    width,
                ):
                    raise ValueError(
                        f"{tile_name}: image/segmentation shape mismatch"
                    )

            feature_map = np.load(tile["feature_path"])[0].astype(np.float32)
            if feature_map.shape != (256, 64, 64):
                raise ValueError(
                    f"{tile_name}: expected SAM (256,64,64), "
                    f"got {feature_map.shape}"
                )

            overlapping_annotations = [
                item
                for item in annotations
                if bounds_intersect(item["bounds"], segmentation_bounds)
            ]
            annotation_map = rasterize(
                [
                    (item["geometry"], item["annotation_id"] + 1)
                    for item in overlapping_annotations
                ],
                out_shape=(height, width),
                transform=segmentation_transform,
                fill=0,
                all_touched=False,
                dtype=np.uint32,
            )

            valid_candidates = []
            candidate_mask_ids = [
                int(value)
                for value in np.unique(segmentation)
                if value >= 0
            ]
            for mask_id in candidate_mask_ids:
                mask = segmentation == mask_id
                area = int(mask.sum())
                if area == 0:
                    continue
                annotation_pixels = annotation_map[mask]
                labeled = annotation_pixels > 0
                labeled_count = int(labeled.sum())
                if labeled_count == 0:
                    skipped_masks["no_annotation_overlap"] += 1
                    continue
                coverage = labeled_count / area
                annotation_counts = np.bincount(
                    annotation_pixels[labeled],
                    minlength=max_annotation_id + 2,
                )
                present_annotation_ids = np.nonzero(annotation_counts)[0] - 1
                present_annotation_ids = [
                    int(value)
                    for value in present_annotation_ids
                    if int(value) in annotation_id_to_index
                ]
                if not present_annotation_ids:
                    skipped_masks["unknown_annotation"] += 1
                    continue
                category_counts = np.zeros(
                    len(class_values_all),
                    dtype=np.int64,
                )
                for annotation_id in present_annotation_ids:
                    index = annotation_id_to_index[annotation_id]
                    class_index = class_to_bincount_index[
                        int(annotation_categories[index])
                    ]
                    category_counts[class_index] += int(
                        annotation_counts[annotation_id + 1]
                    )
                category = int(
                    class_values_all[int(category_counts.argmax())]
                )
                matching_annotation_ids = [
                    annotation_id
                    for annotation_id in present_annotation_ids
                    if int(
                        annotation_categories[
                            annotation_id_to_index[annotation_id]
                        ]
                    )
                    == category
                ]
                dominant_annotation_id = max(
                    matching_annotation_ids,
                    key=lambda value: int(
                        annotation_counts[value + 1]
                    ),
                )
                dominant_index = annotation_id_to_index[
                    dominant_annotation_id
                ]
                purity = float(
                    category_counts.max() / max(labeled_count, 1)
                )
                if coverage < args.min_coverage:
                    skipped_masks["coverage_below_threshold"] += 1
                    continue
                if purity < args.min_label_purity:
                    skipped_masks["purity_below_threshold"] += 1
                    continue
                pooled = pool_sam_features(feature_map, mask)
                if pooled is None:
                    skipped_masks["no_active_sam_cell"] += 1
                    continue
                sam_mean, sam_max, active_cells = pooled
                valid_candidates.append(
                    {
                        "mask_id": mask_id,
                        "mask": mask,
                        "area": area,
                        "category": category,
                        "annotation_id": dominant_annotation_id,
                        "source": annotations[dominant_index]["source"],
                        "coverage": coverage,
                        "purity": purity,
                        "sam_mean": sam_mean,
                        "sam_max": sam_max,
                        "active_cells": active_cells,
                    }
                )

            hyperspectral_tile = warp_hyperspectral_to_tile(
                hyperspectral,
                source_crs,
                segmentation_bounds,
                segmentation_crs,
                segmentation_transform,
                height,
                width,
                args.resampling,
            )
            valid_hsi = np.any(hyperspectral_tile != 0, axis=0)
            labeled_class_grid = np.zeros(
                (height, width),
                dtype=np.uint16,
            )
            labeled_mask_id_grid = np.zeros(
                (height, width),
                dtype=np.uint32,
            )
            kept = 0
            for candidate in valid_candidates:
                hsi_mask = candidate["mask"] & valid_hsi
                hsi_pixels = int(hsi_mask.sum())
                if hsi_pixels == 0:
                    skipped_masks["no_valid_hyperspectral_pixel"] += 1
                    continue
                hsi_values = hyperspectral_tile[:, hsi_mask].T.astype(
                    np.float32
                )
                hsi_mean = hsi_values.mean(axis=0).astype(np.float32)
                hsi_std = hsi_values.std(axis=0).astype(np.float32)
                sam_mean_rows.append(candidate["sam_mean"])
                sam_max_rows.append(candidate["sam_max"])
                hsi_mean_rows.append(hsi_mean)
                hsi_std_rows.append(hsi_std)
                labels.append(candidate["category"])
                group_ids.append(candidate["annotation_id"])
                mask_ids.append(candidate["mask_id"])
                tile_indices.append(tile_index)
                source_indices.append(source_to_index[candidate["source"]])
                coverage_values.append(candidate["coverage"])
                purity_values.append(candidate["purity"])
                mask_areas.append(candidate["area"])
                active_sam_cells.append(candidate["active_cells"])
                hsi_pixel_counts.append(hsi_pixels)
                labeled_class_grid[candidate["mask"]] = candidate[
                    "category"
                ]
                labeled_mask_id_grid[candidate["mask"]] = (
                    candidate["mask_id"] + 1
                )
                samples.append(
                    {
                        "tile": tile_name,
                        "mask_id": candidate["mask_id"],
                        "annotation_id": candidate["annotation_id"],
                        "source": candidate["source"],
                        "category": candidate["category"],
                        "area_px": candidate["area"],
                        "coverage": candidate["coverage"],
                        "purity": candidate["purity"],
                        "active_sam_cells": candidate["active_cells"],
                        "hsi_pixels": hsi_pixels,
                    }
                )
                kept += 1

            with rasterio.open(
                tile["segmentation_path"]
            ) as segmentation_source:
                profile = segmentation_source.profile.copy()
            profile.update(
                driver="GTiff",
                dtype="uint16",
                count=1,
                nodata=0,
                compress="deflate",
            )
            class_path = (
                labeled_segmentation_dir
                / f"{tile_name}_labeled_classes.tif"
            )
            with rasterio.open(class_path, "w", **profile) as destination:
                destination.write(labeled_class_grid, 1)

            mask_id_profile = profile.copy()
            mask_id_profile.update(
                dtype="uint32",
                nodata=0,
                compress="deflate",
            )
            mask_id_path = (
                labeled_segmentation_dir
                / f"{tile_name}_labeled_mask_ids.tif"
            )
            with rasterio.open(
                mask_id_path,
                "w",
                **mask_id_profile,
            ) as destination:
                destination.write(labeled_mask_id_grid, 1)

            tile_summaries[tile_name] = {
                "raw_amg_masks": len(candidate_mask_ids),
                "overlapping_annotations": len(overlapping_annotations),
                "valid_hyperspectral_pixels": int(valid_hsi.sum()),
                "kept": kept,
                "labeled_classes": str(
                    class_path.relative_to(out_dir)
                ),
                "labeled_mask_ids": str(
                    mask_id_path.relative_to(out_dir)
                ),
            }
            print(
                f"{tile_name}: raw={len(candidate_mask_ids)}, "
                f"kept={kept}"
            )

    if not labels:
        raise ValueError("no labeled AMG masks passed the filters")

    sam_mean = np.stack(sam_mean_rows).astype(np.float32)
    sam_max = np.stack(sam_max_rows).astype(np.float32)
    hsi_mean = np.stack(hsi_mean_rows).astype(np.float32)
    hsi_std = np.stack(hsi_std_rows).astype(np.float32)
    sam_features = np.concatenate([sam_mean, sam_max], axis=1)
    hyperspectral_features = np.concatenate([hsi_mean, hsi_std], axis=1)
    features = np.concatenate(
        [sam_features, hyperspectral_features],
        axis=1,
    ).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    group_ids = np.asarray(group_ids, dtype=np.int32)
    mask_ids = np.asarray(mask_ids, dtype=np.int32)
    tile_indices = np.asarray(tile_indices, dtype=np.int16)
    source_indices = np.asarray(source_indices, dtype=np.int8)
    coverage_values = np.asarray(coverage_values, dtype=np.float32)
    purity_values = np.asarray(purity_values, dtype=np.float32)
    mask_areas = np.asarray(mask_areas, dtype=np.int32)
    active_sam_cells = np.asarray(active_sam_cells, dtype=np.int32)
    hsi_pixel_counts = np.asarray(hsi_pixel_counts, dtype=np.int32)

    np.savez_compressed(
        out_dir / "mask_features.npz",
        features=features,
        sam_features=sam_features,
        hyperspectral_features=hyperspectral_features,
        sam_mean=sam_mean,
        sam_max=sam_max,
        hsi_mean=hsi_mean,
        hsi_std=hsi_std,
        labels=labels,
        group_ids=group_ids,
        annotation_ids=group_ids,
        mask_ids=mask_ids,
        tile_indices=tile_indices,
        source_indices=source_indices,
        coverage=coverage_values,
        purity=purity_values,
        mask_areas=mask_areas,
        active_sam_cells=active_sam_cells,
        hsi_pixel_counts=hsi_pixel_counts,
    )

    with (out_dir / "samples.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "tile",
                "mask_id",
                "annotation_id",
                "source",
                "category",
                "area_px",
                "coverage",
                "purity",
                "active_sam_cells",
                "hsi_pixels",
            ]
        )
        for sample in samples:
            writer.writerow(
                [
                    sample["tile"],
                    sample["mask_id"],
                    sample["annotation_id"],
                    sample["source"],
                    sample["category"],
                    sample["area_px"],
                    sample["coverage"],
                    sample["purity"],
                    sample["active_sam_cells"],
                    sample["hsi_pixels"],
                ]
            )

    with (out_dir / "labeled_masks.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "tile",
                "mask_id",
                "annotation_id",
                "source",
                "category",
                "area_px",
                "coverage",
                "purity",
                "hsi_pixels",
            ]
        )
        for sample in samples:
            writer.writerow(
                [
                    sample["tile"],
                    sample["mask_id"],
                    sample["annotation_id"],
                    sample["source"],
                    sample["category"],
                    sample["area_px"],
                    sample["coverage"],
                    sample["purity"],
                    sample["hsi_pixels"],
                ]
            )

    class_counts = Counter(labels.tolist())
    group_class_counts = defaultdict(set)
    for group_id, category in zip(group_ids.tolist(), labels.tolist()):
        group_class_counts[int(group_id)].add(int(category))
    inconsistent_groups = {
        str(group_id): sorted(categories)
        for group_id, categories in group_class_counts.items()
        if len(categories) > 1
    }
    summary = {
        "annotation_source": str(Path(args.annotations).resolve()),
        "tile_dir": str(Path(args.tile_dir).resolve()),
        "segmentation_dir": str(Path(args.segmentation_dir).resolve()),
        "hyperspectral_source": str(
            Path(args.hyperspectral).resolve()
        ),
        "hyperspectral_crs": str(source_crs),
        "resampling": args.resampling,
        "filters": {
            "min_coverage": args.min_coverage,
            "min_label_purity": args.min_label_purity,
        },
        "annotations_total": len(annotation_features),
        "annotations_with_geometry": len(annotations),
        "skipped_annotations": skipped_annotations,
        "tiles": [tile["name"] for tile in tiles],
        "tile_summaries": tile_summaries,
        "labeled_segmentation_dir": str(
            labeled_segmentation_dir.relative_to(out_dir)
        ),
        "labeled_segmentation_note": (
            "Each pixel is the class assigned to its AMG mask; 0 is "
            "unlabeled. The matching labeled_mask_ids raster stores "
            "mask_id + 1 for traceability."
        ),
        "raw_amg_masks": sum(
            item["raw_amg_masks"] for item in tile_summaries.values()
        ),
        "samples": int(len(labels)),
        "annotation_groups": int(len(np.unique(group_ids))),
        "feature_dim": int(features.shape[1]),
        "sam_dim": int(sam_features.shape[1]),
        "hyperspectral_dim": int(hyperspectral_features.shape[1]),
        "sam_features": "mask-weighted mean(256) + max(256)",
        "hyperspectral_features": "mask mean(72) + standard deviation(72)",
        "class_counts": {
            str(key): int(value)
            for key, value in sorted(class_counts.items())
        },
        "source_sample_counts": {
            source_names[index]: int((source_indices == index).sum())
            for index in range(len(source_names))
        },
        "sample_count_per_annotation": {
            str(key): int(value)
            for key, value in sorted(
                Counter(group_ids.tolist()).items()
            )
        },
        "inconsistent_annotation_groups": inconsistent_groups,
        "skipped_masks": dict(sorted(skipped_masks.items())),
        "coverage_stats": {
            "min": float(coverage_values.min()),
            "median": float(np.median(coverage_values)),
            "mean": float(coverage_values.mean()),
            "max": float(coverage_values.max()),
        },
        "purity_stats": {
            "min": float(purity_values.min()),
            "median": float(np.median(purity_values)),
            "mean": float(purity_values.mean()),
            "max": float(purity_values.max()),
        },
        "mask_area_stats": {
            "min": int(mask_areas.min()),
            "median": float(np.median(mask_areas)),
            "mean": float(mask_areas.mean()),
            "max": int(mask_areas.max()),
        },
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
