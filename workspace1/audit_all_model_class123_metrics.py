#!/usr/bin/env python
"""Collect class-1/2/3 and merged farmland metrics from model metrics."""

import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "workspace35_model_metric_audit"
EXCLUDED_PARTS = {
    "smoke_model",
    "specialist_1_vs_3",
    "workspace24_hsi_13_refine",
}


def numeric_keys(values):
    result = []
    for value in values:
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            pass
    return sorted(result)


def iter_metric_blocks(payload, path=()):
    if isinstance(payload, dict):
        if (
            isinstance(payload.get("per_class"), dict)
            and "confusion_matrix" in payload
        ):
            yield path, payload
        for key, value in payload.items():
            yield from iter_metric_blocks(value, path + (str(key),))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            yield from iter_metric_blocks(
                value,
                path + (str(index),),
            )


def find_class_values(payload, metrics):
    class_values = payload.get("class_values")
    if isinstance(class_values, list):
        return sorted(int(value) for value in class_values)
    return numeric_keys(metrics["per_class"].keys())


def metric_item(per_class, class_values, class_value, indexed_keys):
    if indexed_keys:
        return per_class[str(class_values.index(class_value))]
    return per_class[str(class_value)]


def merged_farmland_metrics(class_values, metrics):
    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    if confusion.shape != (len(class_values), len(class_values)):
        return None
    farmland_indices = [
        index
        for index, value in enumerate(class_values)
        if value in (1, 2, 3)
    ]
    other_indices = [
        index
        for index, value in enumerate(class_values)
        if value not in (1, 2, 3)
    ]
    if not farmland_indices:
        return None
    tp = int(
        confusion[
            np.ix_(farmland_indices, farmland_indices)
        ].sum()
    )
    fn = int(
        confusion[
            np.ix_(farmland_indices, other_indices)
        ].sum()
    )
    fp = int(
        confusion[
            np.ix_(other_indices, farmland_indices)
        ].sum()
    )
    tn = int(
        confusion[
            np.ix_(other_indices, other_indices)
        ].sum()
    )
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluation_name(path):
    path_text = "/".join(path)
    if "train" in path_text.lower():
        return None
    if "test" in path_text.lower():
        evaluation_type = "test"
    elif "validation" in path_text.lower() or "val_" in path_text.lower():
        evaluation_type = "validation"
    else:
        evaluation_type = "validation_variant"
    variant_parts = [
        part
        for part in path
        if part not in {
            "metrics",
            "validation_metrics",
            "test_metrics",
            "specialist_validation_metrics",
            "all_metrics",
            "supported_metrics",
        }
    ]
    variant = "/".join(variant_parts) if variant_parts else "default"
    if path and "all_metrics" in path:
        variant += "/all"
    if path and "supported_metrics" in path:
        variant += "/supported"
    return evaluation_type, variant


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    metrics_paths = sorted(ROOT.glob("workspace*/**/metrics.json"))
    for metrics_path in metrics_paths:
        relative = metrics_path.relative_to(ROOT)
        if any(part in EXCLUDED_PARTS for part in relative.parts):
            continue
        if "smoke" in str(relative).lower():
            continue
        try:
            payload = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )
        except Exception as error:
            skipped.append(
                {
                    "path": str(relative),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            continue
        for block_path, metrics in iter_metric_blocks(payload):
            evaluation = evaluation_name(block_path)
            if evaluation is None:
                continue
            evaluation_type, variant = evaluation
            class_values = find_class_values(payload, metrics)
            indexed_keys = "workspace27_sam_gat" in relative.as_posix()
            if indexed_keys:
                class_values = [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    13,
                ]
            if not {1, 2, 3}.issubset(set(class_values)):
                skipped.append(
                    {
                        "path": str(relative),
                        "block": "/".join(block_path),
                        "reason": "missing_class_1_2_3",
                        "class_values": class_values,
                    }
                )
                continue
            merged = merged_farmland_metrics(class_values, metrics)
            if merged is None:
                skipped.append(
                    {
                        "path": str(relative),
                        "block": "/".join(block_path),
                        "reason": "confusion_shape_mismatch",
                    }
                )
                continue
            per_class = metrics["per_class"]
            model_path = metrics_path.parent.relative_to(ROOT).as_posix()
            if variant != "default":
                model_path = f"{model_path}[{variant}]"
            row = {
                "workspace": relative.parts[0],
                "model": model_path,
                "evaluation": evaluation_type,
                "class_values": ",".join(
                    str(value) for value in class_values
                ),
                "accuracy": float(metrics.get("accuracy", math.nan)),
                "macro_f1": float(metrics.get("macro_f1", math.nan)),
            }
            for class_value in (1, 2, 3):
                item = metric_item(
                    per_class,
                    class_values,
                    class_value,
                    indexed_keys,
                )
                row[f"class{class_value}_precision"] = float(
                    item["precision"]
                )
                row[f"class{class_value}_recall"] = float(
                    item["recall"]
                )
                row[f"class{class_value}_f1"] = float(item["f1"])
                row[f"class{class_value}_support"] = int(
                    item.get("support", 0)
                )
            row.update(
                {
                    "merged_precision": merged["precision"],
                    "merged_recall": merged["recall"],
                    "merged_f1": merged["f1"],
                    "merged_tp": merged["tp"],
                    "merged_fp": merged["fp"],
                    "merged_fn": merged["fn"],
                    "merged_tn": merged["tn"],
                    "source_metrics": str(relative),
                    "metric_path": "/".join(block_path),
                }
            )
            rows.append(row)

    rows.sort(
        key=lambda row: (
            row["workspace"],
            row["model"],
            row["evaluation"],
            row["metric_path"],
        )
    )
    write_csv(OUT_DIR / "all_model_class123_metrics.csv", rows)

    # Prefer test over validation for each model/evaluation.
    preferred = {}
    priority = {
        "test": 2,
        "validation": 1,
        "validation_variant": 1,
    }
    for row in rows:
        key = (row["workspace"], row["model"])
        current = preferred.get(key)
        if current is None or priority[row["evaluation"]] > priority[
            current["evaluation"]
        ]:
            preferred[key] = row
    preferred_rows = sorted(
        preferred.values(),
        key=lambda row: (
            row["workspace"],
            row["model"],
        ),
    )
    write_csv(
        OUT_DIR / "preferred_evaluation_class123_metrics.csv",
        preferred_rows,
    )
    top_rows = sorted(
        preferred_rows,
        key=lambda row: row["merged_f1"],
        reverse=True,
    )[:30]
    write_csv(
        OUT_DIR / "top30_by_merged_f1.csv",
        top_rows,
    )
    validation_rows = [
        row for row in rows
        if row["evaluation"] == "validation"
    ]
    test_rows = [
        row for row in rows
        if row["evaluation"] == "test"
    ]
    validation_variant_rows = [
        row for row in rows
        if row["evaluation"] == "validation_variant"
    ]
    write_csv(
        OUT_DIR / "validation_class123_metrics.csv",
        validation_rows,
    )
    write_csv(
        OUT_DIR / "test_class123_metrics.csv",
        test_rows,
    )
    write_csv(
        OUT_DIR / "validation_variant_class123_metrics.csv",
        validation_variant_rows,
    )
    best_validation_by_workspace = {}
    for row in validation_rows:
        workspace = row["workspace"]
        current = best_validation_by_workspace.get(workspace)
        if current is None or row["merged_f1"] > current["merged_f1"]:
            best_validation_by_workspace[workspace] = row
    best_rows = sorted(
        best_validation_by_workspace.values(),
        key=lambda row: row["merged_f1"],
        reverse=True,
    )
    write_csv(
        OUT_DIR / "best_validation_by_workspace.csv",
        best_rows,
    )
    summary = {
        "metric_files": len(metrics_paths),
        "evaluation_rows": len(rows),
        "preferred_model_rows": len(preferred_rows),
        "skipped": skipped,
        "outputs": [
            "all_model_class123_metrics.csv",
            "preferred_evaluation_class123_metrics.csv",
            "top30_by_merged_f1.csv",
            "validation_class123_metrics.csv",
            "test_class123_metrics.csv",
            "validation_variant_class123_metrics.csv",
            "best_validation_by_workspace.csv",
        ],
    }
    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
