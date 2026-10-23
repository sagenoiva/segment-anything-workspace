import os
import sys

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling

TIF = r"E:\code_python\orbook\segment-anything\img\340822000061_2025_0.5m.tif"
SEG_NPY = r"F:\project\output\segmentation_map.npy"
OUT_DIR = r"F:\project\output\preview"

ZOOM_REGIONS = [
    (900, 900, 500, 500),
    (3000, 3000, 500, 500),
    (5000, 1200, 500, 500),
]


def read_rgb_downsampled(tif, target_w):
    with rasterio.open(tif) as ds:
        scale = target_w / ds.width
        target_h = max(1, int(ds.height * scale))
        data = ds.read(
            [1, 2, 3] if ds.count >= 3 else [1],
            out_shape=(3, target_h, target_w),
            resampling=Resampling.bilinear,
        )
    data = np.moveaxis(data, 0, -1)
    if data.dtype != np.uint8:
        d = data.astype(np.float64)
        dmin, dmax = d.min(), d.max()
        data = ((d - dmin) / (dmax - dmin + 1e-8) * 255).astype(np.uint8)
    if data.ndim == 2:
        data = np.stack([data] * 3, axis=-1)
    elif data.shape[2] == 1:
        data = np.repeat(data, 3, axis=-1)
    return data


def seg_to_rgb(seg):
    valid = seg >= 0
    h, w = seg.shape
    rng = np.random.RandomState(42)
    ids = np.unique(seg[valid])
    colors = {int(i): rng.randint(0, 256, 3) for i in ids}
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i in ids:
        rgb[seg == i] = colors[int(i)]
    return rgb


def overlay(image, seg_rgb, alpha=0.5):
    return (image.astype(np.float32) * (1 - alpha) +
            seg_rgb.astype(np.float32) * alpha).astype(np.uint8)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    seg = np.load(SEG_NPY)
    sh, sw = seg.shape
    target_w = 1600
    img = read_rgb_downsampled(TIF, target_w)
    ih, iw = img.shape[:2]

    seg_small = cv2.resize(seg, (iw, ih), interpolation=cv2.INTER_NEAREST)
    seg_rgb = seg_to_rgb(seg_small)
    ov = overlay(img, seg_rgb)
    cv2.imwrite(os.path.join(OUT_DIR, "01_full_overlay.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    print(f"saved 01_full_overlay.png ({iw}x{ih})")

    for i, (cx, cy, half_w, half_h) in enumerate(ZOOM_REGIONS):
        x1, y1 = max(0, cx - half_w // 2), max(0, cy - half_h // 2)
        x2, y2 = min(sw, x1 + half_w), min(sh, y1 + half_h)
        zoom_img = img[y1 * ih // sh:y2 * ih // sh, x1 * iw // sw:x2 * iw // sw]
        zoom_seg = seg_small[y1 * ih // sh:y2 * ih // sh, x1 * iw // sw:x2 * iw // sw]
        zoom_rgb = seg_to_rgb(zoom_seg)
        zoom_ov = overlay(zoom_img, zoom_rgb)
        out = os.path.join(OUT_DIR, f"0{i+2}_zoom_{x1}_{y1}.png")
        cv2.imwrite(out, cv2.cvtColor(zoom_ov, cv2.COLOR_RGB2BGR))
        print(f"saved {os.path.basename(out)}")

    print(f"\nDone. Open: {OUT_DIR}")


if __name__ == "__main__":
    main()
