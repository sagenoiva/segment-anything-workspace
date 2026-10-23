#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
auto_tile_process.py — 将大TIFF切块为512x512 PNG，
逐块调用 run.main()（一次加载模型，AMG+SLIC-SAM 合跑），
结果存到 F:\桌面\111，支持断点续跑。
"""
import os
import shutil
from pathlib import Path

import torch
from PIL import Image
from run import main as run_main
from segment_anything import sam_model_registry

# ─── 路径配置 ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIF_PATH = Path("F:\project") / "img" / "340822000061_2025_0.5m.tif"
TILES_DIR = Path("F:\project") / "tiles_temp"
OUTPUT_ROOT = Path(r"F:\project\111")
checkpoint = os.path.join(PROJECT_ROOT, "sam_vit_h_4b8939.pth")

TILE_SIZE = 512


def split_tif_to_png():
    """切块。"""
    print(f"[切割] 加载 TIFF: {TIF_PATH}")
    im = Image.open(TIF_PATH)
    w, h = im.size
    print(f"[切割] 图像尺寸: {w} x {h}")

    cols = w // TILE_SIZE
    rows = h // TILE_SIZE
    print(f"[切割] 切块数: {rows}行 x {cols}列 = {rows * cols} 块")
    print(f"[切割] 丢弃边缘: 右 {w - cols * TILE_SIZE}px, 下 {h - rows * TILE_SIZE}px")

    TILES_DIR.mkdir(exist_ok=True)

    tiles = []
    for r in range(rows):
        for c in range(cols):
            left = c * TILE_SIZE
            upper = r * TILE_SIZE
            box = (left, upper, left + TILE_SIZE, upper + TILE_SIZE)
            tile = im.crop(box)
            png_name = f"tile_r{r:03d}_c{c:03d}.png"
            png_path = TILES_DIR / png_name
            if not png_path.exists():
                tile.save(png_path, "PNG")
            tiles.append((r, c))

    im.close()
    print(f"[切割] 完成，{len(tiles)} 块")
    return tiles


def is_tile_completed(tile_label: str) -> bool:
    """判断某切块是否已完成。"""
    tile_dir = OUTPUT_ROOT / tile_label
    if not tile_dir.exists():
        return False
    return True


def move_output(src_dir: Path, dst_dir: Path, tile_label: str):
    """移动输出到目标，失败则逐文件拷贝。"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src_dir.exists():
        return
    try:
        shutil.move(str(src_dir), str(dst_dir))
    except (PermissionError, OSError):
        print(f"  [{tile_label}] move failed, copying...")
        for item in src_dir.iterdir():
            dst_item = dst_dir / item.name
            if item.is_dir():
                shutil.copytree(str(item), str(dst_item), dirs_exist_ok=True)
            else:
                shutil.copy2(str(item), str(dst_item))


def process_tile(model, r: int, c: int):
    tile_label = f"R{r:03d}_C{c:03d}"
    img_name = f"tile_r{r:03d}_c{c:03d}.png"

    tmp_dir = OUTPUT_ROOT / f".tmp_{tile_label}"   # 临时目录
    final_dir = OUTPUT_ROOT / tile_label            # 最终目录

    # 清理可能残留的旧临时目录
    if tmp_dir.exists():
        shutil.rmtree(str(tmp_dir), ignore_errors=True)

    # 输出到临时目录
    run_main(model, img_root_path=TILES_DIR, img_name=img_name, output_dir=tmp_dir)

    # 原子切换：删除旧结果 → 临时目录重命名为最终目录
    if final_dir.exists():
        shutil.rmtree(str(final_dir), ignore_errors=True)
    tmp_dir.rename(final_dir)



def main():
    # 1. 清理临时目录
    for d in OUTPUT_ROOT.iterdir():
        if d.is_dir() and d.name.startswith(".tmp_"):
            shutil.rmtree(str(d), ignore_errors=True)

    # 2. 切块
    tiles = split_tif_to_png()

    # 3. 确保输出根目录存在
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 4. 检查断点：找出已完成和待处理的
    pending = []
    skipped = 0
    for r, c in tiles:
        tile_label = f"R{r:03d}_C{c:03d}"
        if is_tile_completed(tile_label):
            skipped += 1
        else:
            pending.append((r, c))

    total = len(tiles)
    print(f"\n[状态] 总 {total} 块，已完成 {skipped}，待处理 {len(pending)}")
    if skipped > 0:
        print(f"[续跑] 从第 {skipped + 1}/{total} 块继续")

    # 5.加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading SAM model (ViT-H)...")
    sam = sam_model_registry["vit_h"](checkpoint=checkpoint)
    sam.to(device=device)

    # 5. 逐块处理
    for idx, (r, c) in enumerate(pending):
        tile_label = f"R{r:03d}_C{c:03d}"
        n = skipped + idx + 1
        print(f"\n{'=' * 60}")
        print(f"[{n}/{total}] 处理切块 {tile_label}")
        print(f"{'=' * 60}")
        try:
            process_tile(model=sam,r=r,c=c)
        except Exception as e:
            print(f"[错误] {tile_label} 处理失败: {e}")
            print(f"[提示] 重跑本脚本将从该块继续")





if __name__ == "__main__":
    main()