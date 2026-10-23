#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build same-tile SAM instance graphs for GAT."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.spatial import cKDTree


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], required=True)
    parser.add_argument(
        "--embeddings",
        required=True,
    )
    parser.add_argument(
        "--segmentation-dir",
        required=True,
    )
    parser.add_argument("--adjacency-radius", type=int, default=2)
    parser.add_argument("--knn", type=int, default=4)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def boundary_pairs(segmentation, radius):
    height, width = segmentation.shape
    pairs = set()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            y0 = max(0, -dy)
            y1 = min(height, height - dy)
            x0 = max(0, -dx)
            x1 = min(width, width - dx)
            first = segmentation[y0:y1, x0:x1]
            second = segmentation[
                y0 + dy : y1 + dy,
                x0 + dx : x1 + dx,
            ]
            valid = (
                (first >= 0)
                & (second >= 0)
                & (first != second)
            )
            if not valid.any():
                continue
            values = np.stack(
                [first[valid], second[valid]],
                axis=1,
            )
            values.sort(axis=1)
            pairs.update(map(tuple, np.unique(values, axis=0)))
    return pairs


def mask_centroids(segmentation, mask_ids):
    valid = segmentation >= 0
    ys, xs = np.nonzero(valid)
    values = segmentation[ys, xs]
    max_id = int(values.max())
    counts = np.bincount(values, minlength=max_id + 1)
    sum_x = np.bincount(
        values,
        weights=xs.astype(np.float64),
        minlength=max_id + 1,
    )
    sum_y = np.bincount(
        values,
        weights=ys.astype(np.float64),
        minlength=max_id + 1,
    )
    return np.asarray(
        [
            [
                sum_x[int(mask_id)] / counts[int(mask_id)],
                sum_y[int(mask_id)] / counts[int(mask_id)],
            ]
            for mask_id in mask_ids
        ],
        dtype=np.float64,
    )


def main():
    args = parse_args()
    embeddings = np.load(args.embeddings)
    embedding_key = (
        "embeddings" if "embeddings" in embeddings else "features"
    )
    mask_ids = embeddings["mask_ids"].astype(np.int64)
    tile_indices = embeddings["tile_indices"].astype(np.int64)
    tile_names = [
        str(value) for value in embeddings["tile_names"].tolist()
    ]
    edge_pairs = []
    edge_weights = []
    tile_edge_counts = {}
    for tile_index in sorted(np.unique(tile_indices).tolist()):
        node_indices = np.where(tile_indices == tile_index)[0]
        tile_name = tile_names[tile_index]
        mask_to_node = {
            int(mask_ids[index]): int(index)
            for index in node_indices
        }
        with rasterio.open(
            Path(args.segmentation_dir)
            / f"{tile_name}_segmentation.tif"
        ) as source:
            segmentation = source.read(1)
        raw_pairs = boundary_pairs(
            segmentation,
            args.adjacency_radius,
        )
        pair_weights = {}
        for first_mask, second_mask in raw_pairs:
            if (
                first_mask not in mask_to_node
                or second_mask not in mask_to_node
            ):
                continue
            first = mask_to_node[first_mask]
            second = mask_to_node[second_mask]
            pair = (min(first, second), max(first, second))
            pair_weights[pair] = 1.0

        local_masks = [int(value) for value in mask_ids[node_indices]]
        centroids = mask_centroids(segmentation, local_masks)
        if len(local_masks) > 1:
            neighbors = min(args.knn + 1, len(local_masks))
            distances, indices = cKDTree(centroids).query(
                centroids,
                k=neighbors,
            )
            for row in range(len(local_masks)):
                first = int(node_indices[row])
                for distance, neighbor_row in zip(
                    distances[row].tolist()[1:],
                    indices[row].tolist()[1:],
                ):
                    second = int(node_indices[neighbor_row])
                    pair = (min(first, second), max(first, second))
                    weight = float(
                        np.exp(-distance / 500.0)
                    )
                    pair_weights[pair] = max(
                        pair_weights.get(pair, 0.0),
                        weight,
                    )
        tile_edge_counts[tile_name] = len(pair_weights)
        for (first, second), weight in pair_weights.items():
            edge_pairs.extend([(first, second), (second, first)])
            edge_weights.extend([weight, weight])

    edge_index = np.asarray(edge_pairs, dtype=np.int64).T
    edge_weight = np.asarray(edge_weights, dtype=np.float32)
    payload = {
        "embeddings": embeddings[embedding_key].astype(np.float32),
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "mask_ids": mask_ids,
        "tile_indices": tile_indices,
        "tile_names": np.asarray(tile_names, dtype="U32"),
    }
    for key in ("labels", "group_ids", "soft_labels", "class_values"):
        if key in embeddings:
            payload[key] = embeddings[key]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    summary = {
        "mode": args.mode,
        "nodes": int(len(mask_ids)),
        "undirected_edges": int(len(edge_weight) // 2),
        "directed_edges": int(edge_index.shape[1]),
        "adjacency_radius_pixels": args.adjacency_radius,
        "knn": args.knn,
        "tile_edge_counts": tile_edge_counts,
        "output": str(output.resolve()),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
