#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Combine per-object SAM and hyperspectral features."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


SAM_PATH = Path(r"workspace1\field2_tileclip\mask_features.npz")
SPECTRAL_PATH = Path(r"workspace1\field2_spectral\spectral_features.npz")
OUT_DIR = Path(r"workspace1\field2_combined")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sam = np.load(SAM_PATH)
    spectral = np.load(SPECTRAL_PATH)

    sam_rows = defaultdict(list)
    for index, group in enumerate(sam["group_ids"].astype(np.int64)):
        sam_rows[int(group)].append(index)

    spectral_rows = {}
    spectral_labels = {}
    for index, group in enumerate(spectral["group_ids"].astype(np.int64)):
        group = int(group)
        if group in spectral_rows:
            raise ValueError(f"duplicate spectral object: {group}")
        spectral_rows[group] = index
        spectral_labels[group] = int(spectral["labels"][index])

    features = []
    labels = []
    group_ids = []
    fragment_counts = []
    missing = []

    for group in sorted(spectral_rows):
        sam_indices = sam_rows.get(group)
        if not sam_indices:
            missing.append(group)
            continue
        spectral_index = spectral_rows[group]
        sam_mean = sam["features_mean"][sam_indices].mean(axis=0)
        sam_max = sam["features_max"][sam_indices].mean(axis=0)
        hsi_mean = spectral["features_mean"][spectral_index]
        hsi_std = spectral["features_std"][spectral_index]
        features.append(
            np.concatenate(
                [sam_mean, sam_max, hsi_mean, hsi_std],
                axis=0,
            )
        )
        labels.append(spectral_labels[group])
        group_ids.append(group)
        fragment_counts.append(len(sam_indices))

    features = np.stack(features).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    fragment_counts = np.asarray(fragment_counts, dtype=np.int16)

    np.savez_compressed(
        OUT_DIR / "combined_features.npz",
        features=features,
        labels=labels,
        group_ids=group_ids,
        fragment_counts=fragment_counts,
    )
    summary = {
        "objects": int(len(labels)),
        "feature_dim": int(features.shape[1]),
        "sam_dim": 512,
        "hyperspectral_dim": 144,
        "missing_sam_objects": missing,
        "class_counts": {
            str(key): int(value) for key, value in sorted(Counter(labels.tolist()).items())
        },
        "fragment_count_distribution": {
            str(key): int(value)
            for key, value in sorted(Counter(fragment_counts.tolist()).items())
        },
    }
    (OUT_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
