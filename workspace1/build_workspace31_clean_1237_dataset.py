#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a filtered dataset with final classes 1, 2, 3, and 7."""

import argparse
import csv
import json
import math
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
import shapefile
from affine import Affine
from rasterio.features import rasterize
from rasterio.transform import from_origin

from train_total_sam_multilevel_slca_911 import (
    grouped_stratified_three_way_split,
)


DEFAULT_ROOT = Path(r"workspace31_clean_1237")
FIELD13_SHAPEFILES = [
    r"F:\桌面\数据\filed1\filed1\filed1.shp",
    r"F:\桌面\数据\field3-P1\10.20\10.20Part1.shp",
    r"F:\桌面\数据\field3-P2\field3-P2\New_Shapefile.shp",
    r"F:\桌面\数据\field3-P3\3033.shp",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations",
        default=(
            r"workspace30_total_slca_hsi_911"
            r"\annotations\annotations.geojson"
        ),
    )
    parser.add_argument(
        "--features",
        default=(
            r"workspace30_total_slca_hsi_911"
            r"\dataset\multilevel_features.npz"
        ),
    )
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--out-root",
        default=str(DEFAULT_ROOT),
    )
    parser.add_argument("--region-resolution", type=float, default=10.0)
    parser.add_argument("--region-overlap-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-trials", type=int, default=4000)
    parser.add_argument("--final-classes", default="1,2,3,7")
    parser.add_argument(
        "--allowed-source-categories",
        default="1,2,3,7,11,12",
    )
    parser.add_argument(
        "--field13-remove-categories",
        default="1,2,3",
    )
    parser.add_argument(
        "--merge-map",
        default="11:7,12:7",
    )
    return parser.parse_args()


def parse_int_set(value):
    return {
        int(item)
        for item in value.split(",")
        if item.strip()
    }


def parse_merge_map(value):
    result = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        source, target = item.split(":", 1)
        result[int(source)] = int(target)
    return result


def is_number(value):
    return isinstance(value, (int, float))


def strip_z(value):
    if not isinstance(value, (list, tuple)):
        return value
    if len(value) >= 2 and is_number(value[0]) and is_number(value[1]):
        return [float(value[0]), float(value[1])]
    return [strip_z(item) for item in value]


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


def read_source_geometries(path):
    reader = shapefile.Reader(
        path,
        encoding="utf-8",
        encodingErrors="replace",
    )
    geometries = []
    skipped = []
    for index in range(len(reader)):
        try:
            geometry = reader.shape(index).__geo_interface__
            if not geometry.get("coordinates"):
                raise ValueError("empty_geometry")
            geometry = dict(geometry)
            geometry["coordinates"] = strip_z(geometry["coordinates"])
            geometries.append(geometry)
        except Exception as error:
            skipped.append(
                {
                    "source_index": index,
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
    return geometries, skipped


def build_region_mask(shapefiles, resolution, output_path):
    geometries = []
    skipped = {}
    for path in shapefiles:
        current, current_skipped = read_source_geometries(path)
        geometries.extend(current)
        skipped[path] = current_skipped
    if not geometries:
        raise ValueError("no field1/field3 geometries found")
    bounds = [
        geometry_bounds(geometry)
        for geometry in geometries
    ]
    xmin = min(item[0] for item in bounds) - 100.0
    ymin = min(item[1] for item in bounds) - 100.0
    xmax = max(item[2] for item in bounds) + 100.0
    ymax = max(item[3] for item in bounds) + 100.0
    width = int(math.ceil((xmax - xmin) / resolution))
    height = int(math.ceil((ymax - ymin) / resolution))
    transform = from_origin(xmin, ymax, resolution, resolution)
    mask = rasterize(
        [(geometry, 1) for geometry in geometries],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs="EPSG:32650",
        transform=transform,
        nodata=0,
        compress="deflate",
    ) as destination:
        destination.write(mask, 1)
    overall_bounds = [
        xmin + 100.0,
        ymin + 100.0,
        xmax - 100.0,
        ymax - 100.0,
    ]
    return mask, transform, overall_bounds, skipped


def region_overlap_fraction(geometry, region_mask, transform):
    xmin, ymin, xmax, ymax = geometry_bounds(geometry)
    col_min, row_min = ~transform * (xmin, ymax)
    col_max, row_max = ~transform * (xmax, ymin)
    col_start = max(0, int(math.floor(col_min)) - 1)
    row_start = max(0, int(math.floor(row_min)) - 1)
    col_end = min(region_mask.shape[1], int(math.ceil(col_max)) + 1)
    row_end = min(region_mask.shape[0], int(math.ceil(row_max)) + 1)
    if col_end <= col_start or row_end <= row_start:
        return 0.0
    local_transform = transform * Affine.translation(
        col_start,
        row_start,
    )
    local = rasterize(
        [(geometry, 1)],
        out_shape=(row_end - row_start, col_end - col_start),
        transform=local_transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    ).astype(bool)
    total = int(local.sum())
    if total == 0:
        center_x = (xmin + xmax) / 2.0
        center_y = (ymin + ymax) / 2.0
        col, row = ~transform * (center_x, center_y)
        if (
            0 <= row < region_mask.shape[0]
            and 0 <= col < region_mask.shape[1]
        ):
            return float(region_mask[int(row), int(col)] > 0)
        return 0.0
    region = region_mask[row_start:row_end, col_start:col_end]
    return float((local & region.astype(bool)).sum() / total)


def write_filtered_annotations(
    annotations,
    region_mask,
    region_transform,
    out_path,
    overlap_threshold,
    allowed_source_categories,
    field13_remove_categories,
    final_class_values,
    merge_map,
):
    kept = []
    skipped = Counter()
    region_category_counts = Counter()
    field13_category_counts = Counter()
    group_rules = {}
    filtered_id = 0
    for feature in annotations:
        properties = dict(feature["properties"])
        annotation_id = int(properties["annotation_id"])
        original_category = int(properties["category"])
        fraction = region_overlap_fraction(
            feature["geometry"],
            region_mask,
            region_transform,
        )
        in_field13 = fraction >= overlap_threshold
        region_category_counts[
            (
                "field1_field3" if in_field13 else "other",
                original_category,
            )
        ] += 1
        if in_field13:
            field13_category_counts[original_category] += 1
        reason = None
        if original_category not in allowed_source_categories:
            reason = "other_class"
            skipped[reason] += 1
        elif (
            in_field13
            and original_category in field13_remove_categories
        ):
            reason = "field1_field3_class_1_2_3"
            skipped[reason] += 1
        if reason is not None:
            group_rules[annotation_id] = {
                "kept": False,
                "reason": reason,
                "original_category": original_category,
            }
            continue
        category = merge_map.get(original_category, original_category)
        if category not in final_class_values:
            raise ValueError(
                f"category {original_category} maps to invalid {category}"
            )
        properties.update(
            {
                "annotation_id": annotation_id,
                "filtered_id": filtered_id,
                "original_category": original_category,
                "category": category,
                "in_field1_field3": bool(in_field13),
                "field1_field3_overlap_fraction": float(fraction),
            }
        )
        kept.append(
            {
                "type": "Feature",
                "id": filtered_id,
                "properties": properties,
                "geometry": feature["geometry"],
            }
        )
        group_rules[annotation_id] = {
            "kept": True,
            "category": category,
            "original_category": original_category,
            "in_field1_field3": bool(in_field13),
        }
        filtered_id += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": kept,
                "final_class_values": final_class_values,
                "source_category_counts": dict(
                    sorted(
                        Counter(
                            int(feature["properties"]["category"])
                            for feature in annotations
                        ).items()
                    )
                ),
                "final_category_counts": dict(
                    sorted(
                        Counter(
                            int(feature["properties"]["category"])
                            for feature in kept
                        ).items()
                    )
                ),
                "skipped": dict(sorted(skipped.items())),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    region_rows = []
    for (region_name, category), count in sorted(
        region_category_counts.items()
    ):
        region_rows.append(
            {
                "region": region_name,
                "source_category": category,
                "annotations": int(count),
            }
        )
    return kept, group_rules, skipped, region_rows, field13_category_counts


def normalized_tile_mapping(features_path, segmentation_dir):
    summary = json.loads(
        features_path.with_suffix(".json").read_text(encoding="utf-8")
    )
    processed_names = set(summary["tile_summaries"])
    all_names = [
        path.name[: -len("_segmentation.tif")]
        for path in sorted(
            Path(segmentation_dir).glob("*_segmentation.tif")
        )
    ]
    processed_names_ordered = [
        name for name in all_names if name in processed_names
    ]
    old_to_new = {
        old_index: processed_names_ordered.index(name)
        for old_index, name in enumerate(all_names)
        if name in processed_names
    }
    return processed_names_ordered, old_to_new


def build_filtered_features(
    features_path,
    group_rules,
    output_path,
    segmentation_dir,
    final_class_values,
    merge_map,
):
    data = np.load(features_path)
    old_class_values = [
        int(value) for value in data["class_values"].tolist()
    ]
    old_class_to_index = {
        value: index for index, value in enumerate(old_class_values)
    }
    tile_names, old_to_new_tile = normalized_tile_mapping(
        features_path,
        segmentation_dir,
    )
    keep_indices = []
    new_labels = []
    new_soft_labels = []
    dropped = Counter()
    dropped_category = Counter()
    for index in range(len(data["labels"])):
        group_id = int(data["group_ids"][index])
        rule = group_rules.get(group_id)
        if rule is None or not rule["kept"]:
            reason = "missing_group" if rule is None else rule["reason"]
            dropped[reason] += 1
            dropped_category[
                (
                    reason,
                    int(data["labels"][index]),
                )
            ] += 1
            continue
        category = int(rule["category"])
        keep_indices.append(index)
        new_labels.append(category)
        old_soft = data["soft_labels"][index]
        counts = np.zeros(len(final_class_values), dtype=np.float32)
        for source_category, source_index in old_class_to_index.items():
            target_category = merge_map.get(
                source_category,
                source_category,
            )
            if target_category not in final_class_values:
                continue
            counts[
                final_class_values.index(target_category)
            ] += float(old_soft[source_index])
        total = float(counts.sum())
        if total <= 1e-8:
            counts[final_class_values.index(category)] = 1.0
        else:
            counts /= total
        new_soft_labels.append(counts)
    keep_indices = np.asarray(keep_indices, dtype=np.int64)
    if not len(keep_indices):
        raise ValueError("no samples remain after filtering")
    new_labels = np.asarray(new_labels, dtype=np.int16)
    new_soft_labels = np.stack(new_soft_labels).astype(np.float32)
    old_tile_indices = data["tile_indices"][keep_indices].astype(np.int64)
    new_tile_indices = np.asarray(
        [old_to_new_tile[int(value)] for value in old_tile_indices],
        dtype=np.int16,
    )
    payload = {
        "features": data["features"][keep_indices].astype(np.float32),
        "labels": new_labels,
        "group_ids": data["group_ids"][keep_indices].astype(np.int32),
        "mask_ids": data["mask_ids"][keep_indices].astype(np.int32),
        "tile_indices": new_tile_indices,
        "tile_names": np.asarray(tile_names, dtype="U32"),
        "soft_labels": new_soft_labels,
        "class_values": np.asarray(
            final_class_values,
            dtype=np.int16,
        ),
        "mask_areas": data["mask_areas"][keep_indices].astype(np.int32),
        "coverage": data["coverage"][keep_indices].astype(np.float32),
        "purity": data["purity"][keep_indices].astype(np.float32),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return payload, keep_indices, dropped, dropped_category


def save_split(payload, out_dir, seed, trials):
    train_groups, validation_groups, test_groups, rows = (
        grouped_stratified_three_way_split(
            payload["group_ids"],
            payload["labels"],
            0.1,
            0.1,
            seed,
            trials,
        )
    )
    train_indices = np.where(
        np.isin(payload["group_ids"], list(train_groups))
    )[0]
    validation_indices = np.where(
        np.isin(payload["group_ids"], list(validation_groups))
    )[0]
    test_indices = np.where(
        np.isin(payload["group_ids"], list(test_groups))
    )[0]
    np.savez_compressed(
        out_dir / "split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
    )
    with (out_dir / "group_split.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "split_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "samples", "fraction", "groups"])
        for name, indices in (
            ("training", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        ):
            writer.writerow(
                [
                    name,
                    len(indices),
                    len(indices) / len(payload["labels"]),
                    len(
                        set(
                            payload["group_ids"][indices]
                            .astype(int)
                            .tolist()
                        )
                    ),
                ]
            )
    return {
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(len(test_indices)),
        "train_groups": int(len(train_groups)),
        "validation_groups": int(len(validation_groups)),
        "test_groups": int(len(test_groups)),
        "rows": rows,
    }


def main():
    args = parse_args()
    final_class_values = sorted(parse_int_set(args.final_classes))
    allowed_source_categories = parse_int_set(
        args.allowed_source_categories
    )
    field13_remove_categories = parse_int_set(
        args.field13_remove_categories
    )
    merge_map = parse_merge_map(args.merge_map)
    unknown_merge_targets = {
        value for value in merge_map.values()
        if value not in final_class_values
    }
    if unknown_merge_targets:
        raise ValueError(
            f"merge targets not in final classes: {unknown_merge_targets}"
        )
    out_root = Path(args.out_root)
    annotation_dir = out_root / "annotations"
    dataset_dir = out_root / "dataset"
    split_dir = out_root / "splits"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    region_mask, region_transform, region_bounds, region_skipped = (
        build_region_mask(
            FIELD13_SHAPEFILES,
            args.region_resolution,
            annotation_dir / "field1_field3_region_mask.tif",
        )
    )
    source_payload = json.loads(
        Path(args.annotations).read_text(encoding="utf-8")
    )
    (
        kept_annotations,
        group_rules,
        annotation_skipped,
        region_rows,
        field13_category_counts,
    ) = write_filtered_annotations(
        source_payload["features"],
        region_mask,
        region_transform,
        annotation_dir / "annotations_filtered.geojson",
        args.region_overlap_threshold,
        allowed_source_categories,
        field13_remove_categories,
        final_class_values,
        merge_map,
    )

    features_path = Path(args.features)
    output_features = dataset_dir / "multilevel_features.npz"
    payload, keep_indices, dropped, dropped_category = (
        build_filtered_features(
            features_path,
            group_rules,
            output_features,
            args.segmentation_dir,
            final_class_values,
            merge_map,
        )
    )
    split_summary = save_split(
        payload,
        split_dir,
        args.seed,
        args.split_trials,
    )
    source_summary = json.loads(
        features_path.with_suffix(".json").read_text(encoding="utf-8")
    )
    summary = {
        "experiment": out_root.name,
        "source_annotations": str(Path(args.annotations).resolve()),
        "source_features": str(features_path.resolve()),
        "region_shapefiles": FIELD13_SHAPEFILES,
        "region_bounds": list(region_bounds),
        "region_resolution": args.region_resolution,
        "region_overlap_threshold": args.region_overlap_threshold,
        "region_skipped_geometries": region_skipped,
        "rules": {
            "allowed_source_categories": sorted(
                allowed_source_categories
            ),
            "final_class_values": final_class_values,
            "remove_class_1_2_3_in_field1_field3": True,
            "drop_class_6": True,
            "merge_map": {
                str(source): target
                for source, target in sorted(merge_map.items())
            },
            "drop_other_classes": True,
        },
        "annotations": {
            "source_features": int(len(source_payload["features"])),
            "retained_features": int(len(kept_annotations)),
            "field1_field3_category_counts": {
                str(key): int(value)
                for key, value in sorted(
                    field13_category_counts.items()
                )
            },
            "skipped": dict(sorted(annotation_skipped.items())),
            "region_category_counts": region_rows,
        },
        "samples": {
            "source_samples": int(len(np.load(features_path)["labels"])),
            "retained_samples": int(len(payload["labels"])),
            "retained_groups": int(
                np.unique(payload["group_ids"]).size
            ),
            "feature_dim": int(payload["features"].shape[1]),
            "class_counts": {
                str(value): int((payload["labels"] == value).sum())
                for value in final_class_values
            },
            "dropped": dict(sorted(dropped.items())),
            "dropped_by_reason_and_category": {
                f"{reason}:{category}": int(count)
                for (reason, category), count in sorted(
                    dropped_category.items()
                )
            },
        },
        "split": {
            **split_summary,
            "strategy": "annotation-group-isolated stratified 9/1/1",
        },
        "level_dims": source_summary["level_dims"],
        "outputs": {
            "annotations": str(
                (annotation_dir / "annotations_filtered.geojson").resolve()
            ),
            "region_mask": str(
                (annotation_dir / "field1_field3_region_mask.tif").resolve()
            ),
            "features": str(output_features.resolve()),
            "split_indices": str(
                (split_dir / "split_indices.npz").resolve()
            ),
            "group_split": str(
                (split_dir / "group_split.csv").resolve()
            ),
        },
    }
    output_features.with_suffix(".json").write_text(
        json.dumps(
            {
                "mode": "filtered",
                "samples": int(payload["features"].shape[0]),
                "feature_dim": int(payload["features"].shape[1]),
                "class_values": final_class_values,
                "class_counts": summary["samples"]["class_counts"],
                "level_dims": source_summary["level_dims"],
                "source": summary["source_features"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
