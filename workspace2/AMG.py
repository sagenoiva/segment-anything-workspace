import sys
import os
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import json
import cv2
import torch
import numpy as np
import matplotlib

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

img_name="tile_r010_c010.png"

def deoverlap_masks(masks, image_shape, min_retention_ratio=0.00):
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


def compute_coverage(masks: list, image_shape: tuple) -> dict:
    H, W = image_shape
    covered_map = np.zeros((H, W), dtype=np.int32)
    mask_areas = []
    for ann in masks:
        seg = ann["segmentation"]
        covered_map += seg.astype(np.int32)
        mask_areas.append(ann["area"])
    total_pixels = H * W
    covered_pixels = int((covered_map > 0).sum())
    uncovered_pixels = total_pixels - covered_pixels
    coverage_ratio = covered_pixels / total_pixels
    overlap_pixels = int((covered_map > 1).sum())
    overlap_ratio = overlap_pixels / max(covered_pixels, 1)
    return {
        "total_pixels": total_pixels, "covered_pixels": covered_pixels,
        "uncovered_pixels": uncovered_pixels, "coverage_ratio": coverage_ratio,
        "uncovered_ratio": 1.0 - coverage_ratio, "masks_count": len(masks),
        "avg_mask_area": np.mean(mask_areas) if mask_areas else 0,
        "median_mask_area": np.median(mask_areas) if mask_areas else 0,
        "overlap_pixels": overlap_pixels, "overlap_ratio": overlap_ratio,
        "covered_map": covered_map,
    }


def print_coverage_report(stats: dict) -> None:
    print("\n" + "=" * 55)
    print("              SAM AMG Pixel Coverage Report")
    print("=" * 55)
    print(f"  Total pixels:        {stats['total_pixels']:>12,d}")
    print(f"  Masks count:         {stats['masks_count']:>12,d}")
    print(f"  Avg mask area:       {stats['avg_mask_area']:>12,.1f} px")
    print(f"  Median mask area:    {stats['median_mask_area']:>12,.1f} px")
    print("-" * 55)
    print(f"  Covered pixels:      {stats['covered_pixels']:>12,d}  ({stats['coverage_ratio']:>7.2%})")
    print(f"  Uncovered pixels:    {stats['uncovered_pixels']:>12,d}  ({stats['uncovered_ratio']:>7.2%})")
    print(f"  Overlap pixels:      {stats['overlap_pixels']:>12,d}  ({stats['overlap_ratio']:>7.2%})")
    print("=" * 55 + "\n")


def main():
    from config import AMG_output_dir, root_dir_img
    checkpoint = os.path.join(project_root, "sam_vit_h_4b8939.pth")
    image_path = os.path.join(root_dir_img, img_name)
    output_dir = Path(AMG_output_dir)
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading SAM model (ViT-H)...")
    sam = sam_model_registry["vit_h"](checkpoint=checkpoint)
    sam.to(device=device)

    print(f"Loading image: {image_path}")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    mask_generator = SamAutomaticMaskGenerator(
        model=sam, points_per_side=32, pred_iou_thresh=0.5,
        stability_score_thresh=0.7, crop_n_layers=1,
        crop_n_points_downscale_factor=2, min_mask_region_area=100,
        box_nms_thresh=0.9
    )

    print("Generating masks...")
    masks = mask_generator.generate(image_rgb)
    print(f"Generated {len(masks)} masks")
    if masks:
        areas = [m["area"] for m in masks]
        ious = [m["predicted_iou"] for m in masks]
        print(f"  Area range: {min(areas):.0f} - {max(areas):.0f} pixels")
        print(f"  IoU range:  {min(ious):.3f} - {max(ious):.3f}")

    masks = deoverlap_masks(masks, (h, w))
    cov_stats = compute_coverage(masks, (h, w))
    print_coverage_report(cov_stats)

    # ═══════════════════════════════════════════════════════════
    # 保存实际数据
    # ═══════════════════════════════════════════════════════════
    data_dir = os.path.join(output_dir, "AMG_data")
    masks_png_dir = os.path.join(data_dir, "masks_png")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(masks_png_dir, exist_ok=True)


    # 1. 掩膜元数据 JSON
    masks_meta = []
    for idx, m in enumerate(masks):
        masks_meta.append({
            "id": idx, "bbox": m["bbox"], "area": int(m["area"]),
            "predicted_iou": float(m["predicted_iou"]),
            "stability_score": float(m["stability_score"]),
        })
    with open(os.path.join(data_dir, "masks_meta.json"), "w", encoding="utf-8") as f:
        json.dump(masks_meta, f, ensure_ascii=False, indent=2)
    print(f"Saved mask metadata to: data/masks_meta.json")

    # 2. npy 数组
    masks_array = np.stack([m["segmentation"].astype(np.bool_) for m in masks], axis=0)
    np.savez_compressed(os.path.join(data_dir, "masks.npz"), masks=masks_array)
    np.save(os.path.join(data_dir, "covered_map.npy"), cov_stats["covered_map"])
    print(f"Saved masks.npz + covered_map.npy to: data/")

    # 3 覆盖统计 JSON
    coverage_summary = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
                        for k, v in cov_stats.items() if k != "covered_map"}
    with open(os.path.join(data_dir, "coverage_stats.json"), "w", encoding="utf-8") as f:
        json.dump(coverage_summary, f, ensure_ascii=False, indent=2)
    print(f"Saved coverage stats to: data/coverage_stats.json")

    # 4. png掩码
    rng = np.random.RandomState(42)
    colors = rng.randint(0, 256, (len(masks), 3), dtype=np.uint8)
    print(len(masks))
    seg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, m in enumerate(masks):
        seg_rgb[m['segmentation']] = colors[idx]
    cv2.imwrite(os.path.join(output_dir, '01_mask_id_rgb.png'), cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR))
    print(f'Saved mask ID RGB image to: 01_mask_id_rgb.png')

    # 5. 效果总览图
    alpha = 0.3
    blended = (image_rgb.astype(np.float32) * (1 - alpha) +
               seg_rgb.astype(np.float32) * alpha).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, '02_blended_overlay.png'), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    print(f'Saved blended overlay to: 02_blended_overlay.png')

    # 6. 覆盖度图
    coverage_bool = (cov_stats['covered_map'] > 0)
    cov_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    cov_rgb[~coverage_bool] = [255, 38, 38]   # red
    cov_rgb[coverage_bool] = [38, 217, 38]    # green
    cv2.imwrite(os.path.join(output_dir, '03_coverage_map.png'), cv2.cvtColor(cov_rgb, cv2.COLOR_RGB2BGR))
    print(f'Saved coverage map to: 03_coverage_map.png (coverage={cov_stats["coverage_ratio"]:.1%})')


    print("Done!")


if __name__ == "__main__":
    main()
