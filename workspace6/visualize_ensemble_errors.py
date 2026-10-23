#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize ensemble misclassifications on the original COCO TIFF images."""

import json
from pathlib import Path

import cv2
import numpy as np

from sam_common import build_global_category_map, read_rgb_tif


def segmentation_to_mask(annotation, h, w):
    """Decode one COCO annotation into a boolean mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    segmentation = annotation["segmentation"]

    if isinstance(segmentation, list):
        for polygon in segmentation:
            points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [points], 1)
    else:
        import pycocotools.mask as mask_utils

        rle = mask_utils.frPyObjects(segmentation, h, w)
        decoded = mask_utils.decode(rle)
        decoded = decoded.max(axis=2) if decoded.ndim == 3 else decoded
        mask = (decoded > 0).astype(np.uint8)

    return mask > 0


def draw_error(image_rgb, mask, bbox, text):
    """Draw semi-transparent mask, contour, bbox and label."""
    image = image_rgb.copy()
    overlay = image.copy()
    overlay[mask] = (255, 0, 0)
    image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(image, contours, -1, (255, 255, 0), 2)

    x, y, w, h = [int(v) for v in bbox]
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 0), 2)

    from PIL import Image, ImageDraw, ImageFont

    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    except Exception:
        font = ImageFont.load_default()

    text_y = max(0, y - 20)
    draw.text(
        (x, text_y),
        text,
        fill=(255, 255, 0),
        font=font,
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    return np.asarray(pil_image)


def visualize_errors(
    coco_dir,
    ensemble_json,
    output_dir,
    output_json=None,
):
    """Save annotated images for every ensemble misclassification."""
    coco_dir = Path(coco_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coco_files = sorted(coco_dir.glob("*_coco.json"))
    global_category_map = build_global_category_map(coco_files)
    id_to_name = {gid: name for name, gid in global_category_map.items()}

    data = json.loads(Path(ensemble_json).read_text(encoding="utf-8"))
    error_records = [
        record for record in data["records"]
        if record["actual"] != record["predicted"]
    ]
    if not error_records:
        print("No misclassifications found.")
        return []

    by_image = {}
    for record in error_records:
        by_image.setdefault(record["image"], []).append(record)

    saved = []
    for image_name, records in sorted(by_image.items()):
        image_path = coco_dir / image_name
        coco_path = coco_dir / f"{Path(image_name).stem}_coco.json"
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        ann_by_id = {int(ann["id"]): ann for ann in coco["annotations"]}
        h, w = coco["images"][0]["height"], coco["images"][0]["width"]

        image = read_rgb_tif(image_path)
        summary = []
        for record in records:
            ann = ann_by_id[int(record["ann_id"])]
            mask = segmentation_to_mask(ann, h, w)
            actual_name = id_to_name[int(record["actual"])]
            predicted_name = id_to_name[int(record["predicted"])]
            text = f"真实:{actual_name}  预测:{predicted_name}"

            image = draw_error(image, mask, ann["bbox"], text)
            summary.append({
                "ann_id": int(record["ann_id"]),
                "actual": actual_name,
                "predicted": predicted_name,
                "votes": record.get("votes"),
                "tie": record.get("tie", False),
            })
            print(
                f"{image_name} ann={record['ann_id']}: "
                f"{actual_name} -> {predicted_name}"
            )

        out_path = output_dir / f"{Path(image_name).stem}_errors.png"
        ok, buffer = cv2.imencode(
            ".png",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        )
        if not ok:
            raise RuntimeError(f"failed to encode PNG for {image_name}")
        out_path.write_bytes(buffer.tobytes())
        saved.append({"image": image_name, "output": str(out_path), "errors": summary})
        print(f"Saved: {out_path}")

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(saved, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved summary: {output_path}")

    return saved


if __name__ == "__main__":
    COCO_DIR = r"E:\code_python\orbook\segment-anything\coco_tif"
    ENSEMBLE_JSON = r"E:\code_python\orbook\segment-anything\workspace6\eval_results_ensemble_k5.json"
    OUTPUT_DIR = r"E:\code_python\orbook\segment-anything\workspace6\错误图像"
    OUTPUT_JSON = r"E:\code_python\orbook\segment-anything\workspace6\错误图像\errors_summary.json"

    visualize_errors(
        COCO_DIR,
        ENSEMBLE_JSON,
        OUTPUT_DIR,
        output_json=OUTPUT_JSON,
    )
