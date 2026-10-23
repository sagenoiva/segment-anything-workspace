#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run.py — 一次加载 SAM 模型 + 一次读取图片，
共享模型对象给 AMG 和 SLIC-SAM，两个任务串行执行，
结果统一保存到一个输出目录。
"""

import sys
import os
import json
import time

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 在 import matplotlib 之前设置后端
import matplotlib
matplotlib.use("Agg")

import cv2
import torch
import numpy as np

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
from tqdm import tqdm




def deoverlap_masks(masks, image_shape, min_retention_ratio=0.01):
    """Remove mask overlaps: small masks first, discard if retention < threshold."""
    if len(masks) == 0:
        return masks
    H, W = image_shape

    sorted_indices = sorted(range(len(masks)),
                            key=lambda i: masks[i]['area'])

    original_areas = [m['area'] for m in masks]

    assignment = np.full((H, W), -1, dtype=np.int32)
    for orig_idx in sorted_indices:
        m = masks[orig_idx]
        seg = m['segmentation'].astype(np.bool_)
        available = seg & (assignment < 0)
        if not available.any():
            masks[orig_idx]['segmentation'] = np.zeros((H, W), dtype=np.bool_)
            masks[orig_idx]['area'] = 0
            masks[orig_idx]['bbox'] = [0, 0, 0, 0]
            continue
        assignment[available] = orig_idx
        masks[orig_idx]['segmentation'] = available
        masks[orig_idx]['area'] = int(available.sum())
        ys, xs = np.where(available)
        masks[orig_idx]['bbox'] = [int(xs.min()), int(ys.min()),
                                   int(xs.max() - xs.min() + 1),
                                   int(ys.max() - ys.min() + 1)]

    discarded = 0
    for i in range(len(masks)):
        if original_areas[i] > 0:
            retention = masks[i]['area'] / original_areas[i]
            if retention < min_retention_ratio:
                assignment[assignment == i] = -1
                masks[i]['segmentation'] = np.zeros((H, W), dtype=np.bool_)
                masks[i]['area'] = 0
                masks[i]['bbox'] = [0, 0, 0, 0]
                discarded += 1
    if discarded:
        print(f'  [deoverlap] discarded {discarded} masks (retention < {min_retention_ratio:.0%})')

    return masks


def compute_coverage_amg(masks, image_shape):
    H, W = image_shape
    covered_map = np.zeros((H, W), dtype=np.int32)
    mask_areas = []
    for ann in masks:
        seg = ann["segmentation"]
        covered_map += seg.astype(np.int32)
        mask_areas.append(ann["area"])
    total_pixels = H * W
    covered_pixels = int((covered_map > 0).sum())
    return {
        "total_pixels": total_pixels,
        "covered_pixels": covered_pixels,
        "uncovered_pixels": total_pixels - covered_pixels,
        "coverage_ratio": covered_pixels / total_pixels,
        "masks_count": len(masks),
        "avg_mask_area": float(np.mean(mask_areas)) if mask_areas else 0,
        "overlap_pixels": int((covered_map > 1).sum()),
        "covered_map": covered_map,
    }


def save_amg_visualizations(image_rgb, masks, cov_stats, output_dir):
    if len(masks) == 0:
        print(f"  [AMG viz] no masks, skip"); return
    h, w = image_rgb.shape[:2]

    # 1. mask图
    rng = np.random.RandomState(42)
    colors = rng.randint(0, 256, (len(masks), 3), dtype=np.uint8)
    seg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, m in enumerate(masks):
        seg_rgb[m['segmentation']] = colors[idx]
    cv2.imwrite(os.path.join(output_dir, '01_mask_id_rgb.png'), cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR))
    print(f'  [AMG viz] saved 01_mask_id_rgb.png')

    # 2. 掩码+原图预览
    alpha = 0.3
    blended = (image_rgb.astype(np.float32) * (1 - alpha) +
               seg_rgb.astype(np.float32) * alpha).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, '02_blended_overlay.png'), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    print(f'  [AMG viz] saved 02_blended_overlay.png')

    # 3. 覆盖图
    coverage_bool = (cov_stats['covered_map'] > 0)
    cov_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    cov_rgb[~coverage_bool] = [255, 38, 38]
    cov_rgb[coverage_bool] = [38, 217, 38]
    cv2.imwrite(os.path.join(output_dir, '03_coverage_map.png'), cv2.cvtColor(cov_rgb, cv2.COLOR_RGB2BGR))
    print(f'  [AMG viz] saved 03_coverage_map.png (coverage={cov_stats["coverage_ratio"]:.1%})')

def save_amg_data(masks, cov_stats, output_dir):
    """Save AMG data: masks_meta.json, masks.npz, coverage_stats.json."""
    data_dir = os.path.join(output_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    # 1. mask metadata JSON
    masks_meta = []
    for idx, m in enumerate(masks):
        masks_meta.append({
            "id": idx, "bbox": m["bbox"], "area": int(m["area"]),
            "predicted_iou": float(m["predicted_iou"]),
            "stability_score": float(m["stability_score"]),
        })
    with open(os.path.join(data_dir, "masks_meta.json"), "w", encoding="utf-8") as f:
        json.dump(masks_meta, f, ensure_ascii=False, indent=2)
    print(f"  [AMG data] saved masks_meta.json ({len(masks_meta)} masks)")

    # 2. npy arrays
    masks_array = np.stack([m["segmentation"].astype(np.bool_) for m in masks], axis=0)
    np.savez_compressed(os.path.join(data_dir, "masks.npz"), masks=masks_array)
    np.save(os.path.join(data_dir, "covered_map.npy"), cov_stats["covered_map"])
    print("  [AMG data] saved masks.npz + covered_map.npy")

    # 3. coverage stats JSON
    coverage_summary = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
                        for k, v in cov_stats.items() if k != "covered_map"}
    with open(os.path.join(data_dir, "coverage_stats.json"), "w", encoding="utf-8") as f:
        json.dump(coverage_summary, f, ensure_ascii=False, indent=2)
    print(f"  [AMG data] saved coverage_stats.json (coverage={coverage_summary['coverage_ratio']:.1%})")

def run_amg(model, image_rgb, output_dir):
    """运行 AMG，返回 masks 和 coverage stats。"""
    mask_generator = SamAutomaticMaskGenerator(
        model=model, points_per_side=32, pred_iou_thresh=0.5,
        stability_score_thresh=0.7, crop_n_layers=1,
        crop_n_points_downscale_factor=2, min_mask_region_area=100,
        box_nms_thresh=0.9)

    masks = mask_generator.generate(image_rgb)
    masks = deoverlap_masks(masks, image_rgb.shape[:2])
    cov_stats = compute_coverage_amg(masks, image_rgb.shape[:2])
    print(f"  [AMG] {len(masks)} masks, coverage={cov_stats['coverage_ratio']:.1%}")

    save_amg_data(masks, cov_stats, output_dir)
    save_amg_visualizations(image_rgb, masks, cov_stats, output_dir)
    return masks, cov_stats


def main(model,img_root_path,img_name,output_dir):
    img_bgr=cv2.imread(os.path.join(img_root_path,img_name))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    masks,cov_stats=run_amg(model,img_rgb,output_dir)
