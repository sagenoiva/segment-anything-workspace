#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
morph_postprocess.py — 对已生成的分割掩码结果做形态学后处理（独立脚本，无需重新推理）

输入可以是：
  1) 输出目录（包含 segmentation_map.npy / segmentation_map.tif，如 F:\project\output_fused_nockpt_0）
  2) 单独的 .npy 标签图
  3) 单独的 .tif 标签图（GeoTIFF，保留地理参考）

处理内容：
  1) remove_small_masks  删除面积 < min-mask-area 的孤立小图斑（含大图斑上的小孤岛）
  2) fill_thin_gaps      形态学闭运算填补 1~2px 细缝（按 8 邻域多数标签回填，不扩散真实背景）
  3) fill_small_holes    填补面积 <= max-hole-area 的背景小空洞/缝隙（按边界多数标签回填）

输出（写到 --output 目录，默认 <输入目录>_morph）：
  segmentation_map_morph.tif   带地理参考（输入含地理信息时）
  segmentation_map_morph.npy
  segmentation_map_morph.png
  morph_summary.json           处理前后统计

用法示例：
  python morph_postprocess.py -i F:\project\output_fused_nockpt_0
  python morph_postprocess.py -i F:\project\output_fused_nockpt_0\segmentation_map.tif
  python morph_postprocess.py -i map.npy --min-mask-area 20 --max-hole-area 200
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from tqdm import tqdm

EIGHT = np.ones((3, 3), dtype=bool)


# ═══════════════════════════════════════════════════════════════
# 形态学处理核心
# ═══════════════════════════════════════════════════════════════

def remove_small_masks(full_seg, min_mask_area=50):
    """删除面积 < min_mask_area 的图斑：先整块删除，再清理大图斑上的小孤岛。"""
    ids, counts = np.unique(full_seg, return_counts=True)
    is_mask = ids >= 0
    mask_ids = ids[is_mask]
    mask_counts = counts[is_mask]

    removed = 0

    # 1) 整块面积就小于阈值的图斑
    small_ids = mask_ids[mask_counts < min_mask_area]
    if len(small_ids) > 0:
        small_px = np.isin(full_seg, small_ids)
        removed += int(small_px.sum())
        full_seg[small_px] = -1

    # 2) 大图斑上离散的小孤岛（同一 id 的小连通域）
    big_ids = mask_ids[mask_counts >= min_mask_area]
    for idx in tqdm(big_ids, desc="clean small islands", leave=False):
        mask = full_seg == idx
        if not mask.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        areas = st[:, cv2.CC_STAT_AREA]
        small_comps = np.nonzero((np.arange(n) > 0) & (areas < min_mask_area))[0]
        if len(small_comps) == 0:
            continue
        bad = mask & np.isin(lab, small_comps)
        removed += int(bad.sum())
        full_seg[bad] = -1

    return removed


def _row_mode(vals2d, valid):
    """按行计算众数：只统计 valid=True 位置的取值，并列时取较小值。

    Args:
        vals2d: (N, K) int64
        valid:  (N, K) bool
    Returns:
        (mode, count): (N,) int64, 无有效取值时为 -1 / 0
    """
    N, K = vals2d.shape
    rows = np.repeat(np.arange(N), K)[valid.ravel()]
    vals = vals2d.ravel()[valid.ravel()]
    if len(rows) == 0:
        return np.full(N, -1, dtype=np.int64), np.zeros(N, dtype=np.int64)

    order = np.lexsort((vals, rows))
    rows_s = rows[order]
    vals_s = vals[order]
    same = (rows_s[1:] == rows_s[:-1]) & (vals_s[1:] == vals_s[:-1])
    starts = np.concatenate([[0], np.nonzero(~same)[0] + 1])
    ends = np.concatenate([starts[1:], [len(rows_s)]])
    lengths = ends - starts
    r = rows_s[starts]
    v = vals_s[starts]

    order2 = np.lexsort((-lengths, r))
    _, first = np.unique(r[order2], return_index=True)
    sel = order2[first]

    out_mode = np.full(N, -1, dtype=np.int64)
    out_cnt = np.zeros(N, dtype=np.int64)
    out_mode[r[sel]] = v[sel]
    out_cnt[r[sel]] = lengths[sel]
    return out_mode, out_cnt


def fill_thin_gaps(full_seg, iterations=1, min_votes=1):
    """对掩码集合做形态学闭运算，填补细缝/小洞，不扩散大块背景。

    闭运算作用在“掩码集合”上：被闭运算新覆盖的像素原本是背景(-1)，
    再按 8 邻域中“非背景邻居”的多数标签回填。
    binary_closing 只会在窄缝/缺口处新增像素，平面边界不会被扩散，
    因此投票时忽略背景邻居即可（避免缝隙另一侧尚未回填的背景干扰）。
    """
    h, w = full_seg.shape
    filled = 0
    for _ in range(iterations):
        mask = full_seg >= 0
        if mask.all():
            break
        closed = ndimage.binary_closing(mask, structure=EIGHT)
        newly = closed & ~mask
        if not newly.any():
            break

        ys, xs = np.nonzero(newly)
        nb = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny = np.clip(ys + dy, 0, h - 1)
                nx = np.clip(xs + dx, 0, w - 1)
                nb.append(full_seg[ny, nx].astype(np.int64))
        nb = np.stack(nb, axis=1)
        mode_val, mode_cnt = _row_mode(nb, nb >= 0)
        fill = (mode_val >= 0) & (mode_cnt >= min_votes)
        if not fill.any():
            break
        full_seg[ys[fill], xs[fill]] = mode_val[fill].astype(np.int32)
        filled += int(fill.sum())
    return filled


def fill_small_holes(full_seg, max_hole_area=300, fill_ratio=0.5):
    """填补面积 <= max_hole_area 的背景空洞，按边界多数标签回填。"""
    h, w = full_seg.shape
    bg = full_seg == -1
    lab, n = ndimage.label(bg, structure=EIGHT)
    if n == 0:
        return 0

    comp_ids, comp_areas = np.unique(lab, return_counts=True)
    small = comp_ids[(comp_ids > 0) & (comp_areas <= max_hole_area)]
    if len(small) == 0:
        return 0

    small_mask = np.isin(lab, small)
    border = ndimage.binary_dilation(small_mask, structure=EIGHT) & ~small_mask
    if not border.any():
        return 0

    by, bx = np.nonzero(border)
    border_vals = full_seg[by, bx]

    # 每个边界像素归属到它紧邻的那个小背景组件
    border_comp = np.zeros(len(by), dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny = np.clip(by + dy, 0, h - 1)
            nx = np.clip(bx + dx, 0, w - 1)
            nl = lab[ny, nx]
            ok = (border_comp == 0) & np.isin(nl, small)
            border_comp[ok] = nl[ok]

    valid = (border_comp > 0) & (border_vals >= 0)
    if not valid.any():
        return 0

    pairs = np.stack([border_comp[valid], border_vals[valid]], axis=1)
    uniq, ucounts = np.unique(pairs, axis=0, return_counts=True)

    # 按 (组件, 计数) 排序，每个组件的最后一个条目即边界上最频繁的标签
    order = np.lexsort((ucounts, uniq[:, 0]))
    uniq = uniq[order]
    ucounts = ucounts[order]

    comps = np.unique(uniq[:, 0])
    last = np.searchsorted(uniq[:, 0], comps, side="right") - 1
    best_labels = uniq[last, 1]
    best_counts = ucounts[last]

    total_counts = np.bincount(border_comp[valid], minlength=n + 1)
    ratios = best_counts / np.maximum(total_counts[comps], 1)
    ok = ratios >= fill_ratio
    if not ok.any():
        return 0

    fill_map = np.full(n + 1, -2, dtype=np.int32)
    fill_map[comps[ok]] = best_labels[ok]
    out_vals = fill_map[lab[small_mask]]
    filled = int((out_vals != -2).sum())
    full_seg[small_mask] = np.where(out_vals == -2, full_seg[small_mask], out_vals)
    return filled


def _map_stats(seg):
    uniq, counts = np.unique(seg, return_counts=True)
    covered = int((seg >= 0).sum())
    total = seg.size
    return {
        "masks": int((uniq >= 0).sum()),
        "covered_pixels": covered,
        "total_pixels": int(total),
        "coverage_ratio": float(covered / total),
    }


def morph_cleanup(full_seg, min_mask_area=50, max_hole_area=300,
                  gap_iterations=1, fill_ratio=0.5, verbose=True):
    """对标签图做形态学后处理，返回 (新标签图, 统计字典)。"""
    if full_seg.ndim != 2:
        raise ValueError(f"expected 2D label map, got shape {full_seg.shape}")
    out = full_seg.copy()
    if not np.issubdtype(out.dtype, np.integer):
        out = out.astype(np.int32)

    before = _map_stats(out)
    removed_small = remove_small_masks(out, min_mask_area)
    filled_gaps = fill_thin_gaps(out, iterations=gap_iterations)
    filled_holes = fill_small_holes(out, max_hole_area, fill_ratio)
    after = _map_stats(out)

    summary = {
        "min_mask_area": min_mask_area,
        "max_hole_area": max_hole_area,
        "gap_iterations": gap_iterations,
        "fill_ratio": fill_ratio,
        "removed_small_pixels": removed_small,
        "filled_gap_pixels": filled_gaps,
        "filled_hole_pixels": filled_holes,
        "before": before,
        "after": after,
    }
    if verbose:
        print("  [morph] 删除孤立小图斑像素: %d" % removed_small)
        print("  [morph] 填补细缝像素: %d" % filled_gaps)
        print("  [morph] 填补小空洞像素: %d" % filled_holes)
        print("  [morph] 图斑数 %d -> %d, 覆盖率 %.4f%% -> %.4f%%"
              % (before["masks"], after["masks"],
                 before["coverage_ratio"] * 100, after["coverage_ratio"] * 100))
    return out, summary


# ═══════════════════════════════════════════════════════════════
# 输入 / 输出
# ═══════════════════════════════════════════════════════════════

def read_label_tif(tif_path):
    import rasterio
    with rasterio.open(tif_path) as ds:
        seg = ds.read(1).astype(np.int32)
        geo = {"crs": ds.crs, "transform": ds.transform,
               "width": ds.width, "height": ds.height}
    return seg, geo


def read_geo(tif_path):
    import rasterio
    with rasterio.open(tif_path) as ds:
        return {"crs": ds.crs, "transform": ds.transform,
                "width": ds.width, "height": ds.height}


def write_label_tif(path, seg, geo):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=seg.shape[0], width=seg.shape[1],
                       count=1, dtype="int32", crs=geo["crs"], transform=geo["transform"],
                       compress="lzw") as dst:
        dst.write(seg.astype(np.int32), 1)


def load_map(path):
    """从目录 / .npy / .tif 读取标签图，返回 (seg, geo_or_None, src_dir)。"""
    path = Path(path)
    if path.is_dir():
        npy = path / "segmentation_map.npy"
        tif = path / "segmentation_map.tif"
        if npy.exists():
            seg = np.load(npy)
            geo = read_geo(tif) if tif.exists() else None
            return seg, geo, path
        if tif.exists():
            return (*read_label_tif(tif), path)
        raise FileNotFoundError(f"no segmentation_map.npy/.tif found in {path}")
    if path.suffix.lower() == ".npy":
        seg = np.load(path)
        tif = path.with_suffix(".tif")
        geo = read_geo(tif) if tif.exists() else None
        return seg, geo, path.parent
    if path.suffix.lower() == ".tif":
        seg, geo = read_label_tif(path)
        return seg, geo, path.parent
    raise ValueError(f"unsupported input: {path}")


def main():
    ap = argparse.ArgumentParser(
        description="对已生成的分割标签图做形态学后处理（删孤立小图斑、填细缝与小空洞）")
    ap.add_argument("--input", "-i", required=True,
                    help="输出目录或 segmentation_map.npy/.tif 路径")
    ap.add_argument("--output", "-o", default=None,
                    help="输出目录（默认 <输入目录>_morph）")
    ap.add_argument("--min-mask-area", type=int, default=50,
                    help="删除面积小于该像素数的孤立图斑（默认 50）")
    ap.add_argument("--max-hole-area", type=int, default=300,
                    help="填补面积不超过该像素数的背景空洞/缝隙（默认 300）")
    ap.add_argument("--gap-iterations", type=int, default=1,
                    help="细缝闭运算轮数（默认 1）")
    ap.add_argument("--fill-ratio", type=float, default=0.5,
                    help="空洞边界多数标签占比阈值（默认 0.5）")
    args = ap.parse_args()

    t0 = time.time()
    seg, geo, src_dir = load_map(args.input)
    print(f"Loaded: {args.input}")
    print(f"  shape={seg.shape} dtype={seg.dtype}")

    out, summary = morph_cleanup(
        seg, min_mask_area=args.min_mask_area, max_hole_area=args.max_hole_area,
        gap_iterations=args.gap_iterations, fill_ratio=args.fill_ratio,
    )

    out_dir = Path(args.output) if args.output else Path(str(src_dir) + "_morph")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "segmentation_map_morph.npy", out)

    vis = (out.astype(np.float32) % 256).astype(np.uint8)
    cv2.imwrite(str(out_dir / "segmentation_map_morph.png"), vis)

    if geo is not None:
        tif_path = out_dir / "segmentation_map_morph.tif"
        write_label_tif(tif_path, out, geo)
        print(f"GeoTIFF: {tif_path}")

    with open(out_dir / "morph_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
