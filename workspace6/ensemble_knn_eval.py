#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Majority-vote ensemble of raw-RGB, DINOv2 and SAM KNN predictions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_records(json_path):
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {
        (record["image"], record["ann_id"]): record
        for record in data["records"]
    }


def majority_vote(labels, priority):
    """Return (label, is_tie)."""
    counts = Counter(labels)
    max_count = max(counts.values())
    winners = [label for label, count in counts.items() if count == max_count]
    if len(winners) == 1:
        return winners[0], False
    for label in priority:
        if label in winners:
            return label, True
    return winners[0], True


def evaluate_ensemble(
    raw_rgb_json,
    dinov2_json,
    sam_json,
    output_json=None,
    priority=("raw_rgb", "dinov2", "sam"),
):
    """Combine per-object predictions and compute confusion matrix."""
    sources = {
        "raw_rgb": load_records(raw_rgb_json),
        "dinov2": load_records(dinov2_json),
        "sam": load_records(sam_json),
    }

    common_keys = set(sources["raw_rgb"]) & set(sources["dinov2"]) & set(sources["sam"])
    common_keys = sorted(common_keys)

    actual_list = []
    predicted_list = []
    tie_count = 0
    records = []
    confusion = {}

    for key in common_keys:
        labels = [sources[name][key]["predicted"] for name in priority]
        actual = sources[priority[0]][key]["actual"]
        predicted, is_tie = majority_vote(labels, priority)
        tie_count += int(is_tie)

        actual_list.append(actual)
        predicted_list.append(predicted)
        records.append({
            "image": key[0],
            "ann_id": key[1],
            "actual": int(actual),
            "predicted": int(predicted),
            "votes": {name: int(value) for name, value in zip(priority, labels)},
            "tie": bool(is_tie),
        })
        confusion.setdefault(int(actual), {}).setdefault(int(predicted), 0)
        confusion[int(actual)][int(predicted)] += 1

    actual = np.asarray(actual_list, dtype=np.int32)
    predicted = np.asarray(predicted_list, dtype=np.int32)

    result = {
        "mode": "majority_vote_ensemble",
        "priority": list(priority),
        "total_objects": int(len(actual)),
        "overall_accuracy": float((actual == predicted).mean()) if len(actual) else 0.0,
        "tie_count": int(tie_count),
        "confusion": confusion,
        "records": records,
    }

    print(json.dumps(
        {key: value for key, value in result.items() if key != "records"},
        ensure_ascii=False,
        indent=2,
    ))

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved results: {output_path}")

    return result


if __name__ == "__main__":
    RAW_RGB_JSON = r"E:\code_python\orbook\segment-anything\workspace6\eval_results_raw_rgb_k5.json"
    DINOV2_JSON = r"E:\code_python\orbook\segment-anything\workspace5\db\eval_results_k5.json"
    SAM_JSON = r"E:\code_python\orbook\segment-anything\workspace6\eval_results_sam_k5.json"
    OUTPUT_JSON = r"E:\code_python\orbook\segment-anything\workspace6\eval_results_ensemble_k5.json"

    evaluate_ensemble(
        RAW_RGB_JSON,
        DINOV2_JSON,
        SAM_JSON,
        output_json=OUTPUT_JSON,
    )
