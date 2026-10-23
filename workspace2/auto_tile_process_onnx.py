#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
auto_tile_process_onnx.py — 批量处理指定目录下的所有 TIFF：
每个 TIFF 用 rasterio 加载后单独跑 AMG，不再分块、不再合并栅格。

- 输入：目录（默认 INPUT_DIR，可用命令行前两个参数覆盖）
- 输出：所有结果直接保存到 OUTPUT_ROOT/ 下，保留 <文件名>_segmentation.tif（匹模图）与 <文件名>_features.npy（ONNX encoder 特征图）
- 断点：OUTPUT_ROOT/progress.json 记录已完成文件，重跑会跳过已完成项
"""

import os
import sys
import json
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import onnxruntime as ort
from torchvision.ops.boxes import batched_nms, box_area
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
runtime_root = Path(__file__).resolve().parent / "sam_runtime"
sys.path.insert(0, str(project_root))
if not (project_root / "segment_anything" / "__init__.py").exists():
    sys.path.insert(0, str(runtime_root))

from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from segment_anything.utils.amg import (
    MaskData,
    area_from_rle,
    batch_iterator,
    batched_mask_to_box,
    box_xyxy_to_xywh,
    build_all_layer_point_grids,
    calculate_stability_score,
    coco_encode_rle,
    generate_crop_boxes,
    is_box_near_crop_edge,
    mask_to_rle_pytorch,
    remove_small_regions,
    rle_to_mask,
    uncrop_boxes_xyxy,
    uncrop_masks,
    uncrop_points,
)


def deoverlap_masks(masks, image_shape, min_retention_ratio=0.01):
    """Remove mask overlaps: small masks first, discard if retention is low."""
    if len(masks) == 0:
        return masks
    h, w = image_shape
    sorted_indices = sorted(range(len(masks)), key=lambda i: masks[i]["area"])
    original_areas = [m["area"] for m in masks]

    assignment = np.full((h, w), -1, dtype=np.int32)
    for orig_idx in sorted_indices:
        seg = masks[orig_idx]["segmentation"].astype(np.bool_)
        available = seg & (assignment < 0)
        if not available.any():
            masks[orig_idx]["segmentation"] = np.zeros((h, w), dtype=np.bool_)
            masks[orig_idx]["area"] = 0
            masks[orig_idx]["bbox"] = [0, 0, 0, 0]
            continue
        assignment[available] = orig_idx
        masks[orig_idx]["segmentation"] = available
        masks[orig_idx]["area"] = int(available.sum())
        ys, xs = np.where(available)
        masks[orig_idx]["bbox"] = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1),
        ]

    discarded = 0
    for i in range(len(masks)):
        if original_areas[i] > 0:
            retention = masks[i]["area"] / original_areas[i]
            if retention < min_retention_ratio:
                assignment[assignment == i] = -1
                masks[i]["segmentation"] = np.zeros((h, w), dtype=np.bool_)
                masks[i]["area"] = 0
                masks[i]["bbox"] = [0, 0, 0, 0]
                discarded += 1
    if discarded:
        print(
            f"  [deoverlap] discarded {discarded} masks "
            f"(retention < {min_retention_ratio:.0%})"
        )
    return masks

# 路径与参数配置（可在命令行给出：python auto_tile_process_onnx.py 输入目录 输出目录）
SAM_IMG_SIZE = 1024
PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

CHECKPOINT = project_root / "sam_vit_h_4b8939.pth"
ONNX_ENCODER = project_root / "sam_vit_h_encoder.onnx"
ONNX_DECODER = project_root / "sam_vit_h_decoder.onnx"

INPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else r"E:\code_python\orbook\segment-anything\output\S2_20251208_RGBN_10m_FieldID2"
OUTPUT_ROOT = sys.argv[2] if len(sys.argv) > 2 else r"E:\code_python\orbook\segment-anything\output_mask\S2_20251208_RGBN_10m_FieldID2"

POINTS_PER_SIDE = int(os.environ.get("SAM_POINTS_PER_SIDE", "32"))
POINTS_PER_BATCH = int(os.environ.get("SAM_POINTS_PER_BATCH", "8"))
IOU_THRESH = float(
    os.environ.get("SAM_IOU_THRESH", "0.3")
)
STABILITY_THRESH = float(
    os.environ.get("SAM_STABILITY_THRESH", "0.7")
)
BOX_NMS_THRESH = 0.9
CROP_N_LAYERS = int(
    os.environ.get("SAM_CROP_N_LAYERS", "1")
)
MIN_MASK_REGION_AREA = 100
USE_DEOVERLAP = True
DROP_LARGEST_MULTIMASK = os.environ.get(
    "SAM_DROP_LARGEST_MULTIMASK", "0"
) == "1"
KEEP_MULTIMASK_COUNT = int(
    os.environ.get("SAM_KEEP_MULTIMASK_COUNT", "2")
)
SAVE_FEATURES = os.environ.get("SAM_SAVE_FEATURES", "1") != "0"
SAVE_PROGRESS = os.environ.get("SAM_SAVE_PROGRESS", "1") != "0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class OnnxSamPredictor:
    """ONNX encoder (onnxruntime) + PyTorch decoder (GPU).

    AMG issues thousands of point-prompt calls; running them through the ONNX
    decoder requires CPU<->GPU copies and onnxruntime's CUDA provider is not
    reliable on this machine (falls back to CPU). PyTorch decoder stays on GPU
    tensors, which is the fast path.
    """

    # TODO sam_model要加载vit，onnx也要加载vit，是否可以再尝试纯ort?
    def __init__(self, sam_model, onnx_encoder_path, onnx_decoder_path=None, device="cuda"):
        self.model = sam_model
        self.device = device

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda" else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # ONNX encoder
        self.ort_encoder = ort.InferenceSession(onnx_encoder_path, sess_options=opts, providers=providers)
        self.ort_enc_input = self.ort_encoder.get_inputs()[0].name

        # Prompt encoder + mask decoder stay in PyTorch on GPU.
        self.model.prompt_encoder.to(device)
        self.model.mask_decoder.to(device)
        self.use_onnx_decoder = False
        print("  Using PyTorch decoder (GPU)")

        self.transform = ResizeLongestSide(SAM_IMG_SIZE)
        self._dtype = torch.float32
        self.reset_image()
        self.capture_features = False
        self.captured_features = None

    def reset_image(self):
        self.features = None
        self.original_size = None
        self.input_size = None
        self.actual_tile_size = None
        self.is_image_set = False

    def set_image(self, image_rgb):
        tile_h, tile_w = image_rgb.shape[:2]

        # Match the original SamPredictor preprocessing: resize the longest
        # side to 1024 while preserving aspect ratio, then pad to 1024x1024
        # for the fixed-shape ONNX encoder. Point prompts are transformed to
        # the resized frame, and masks are cropped back to this same frame.
        resized = self.transform.apply_image(image_rgb).astype(np.float32)
        resized_h, resized_w = resized.shape[:2]

        padded = np.zeros((SAM_IMG_SIZE, SAM_IMG_SIZE, 3), dtype=np.float32)
        padded[:resized_h, :resized_w] = resized
        padded = (padded - PIXEL_MEAN) / PIXEL_STD
        padded = np.transpose(padded, (2, 0, 1))[np.newaxis, ...]

        feats = self.ort_encoder.run(None, {self.ort_enc_input: padded.astype(np.float32)})[0]
        if self.capture_features:
            self.captured_features = feats.copy()
            self.capture_features = False
        self.features = torch.from_numpy(feats).to(device=self.device, dtype=self._dtype)
        self.original_size = (tile_h, tile_w)
        self.input_size = (resized_h, resized_w)
        self.actual_tile_size = (tile_h, tile_w)
        self.is_image_set = True


    def predict_torch(self, point_coords, point_labels, multimask_output=True,
                      return_logits=False):
        """Batch point-prompt prediction via PyTorch decoder on GPU.

        Args:
            point_coords: (B, N, 2) torch tensor in tile coordinate frame
            point_labels: (B, N) torch tensor, 1=foreground, 0=background
            multimask_output: if True return 3 candidate masks per point
            return_logits: if True return logits, else thresholded masks

        Returns:
            (masks (B, C, H, W), iou_preds (B, C), low_res_masks (B, C, 256, 256))
        """
        if not self.is_image_set:
            raise RuntimeError("Call set_image(...) first")

        point_coords = point_coords.to(dtype=self._dtype)
        points = (point_coords, point_labels)
        sparse_e, dense_e = self.model.prompt_encoder(points=points, boxes=None, masks=None)

        fh, fw = self.features.shape[-2], self.features.shape[-1]
        pe = self.model.prompt_encoder.get_dense_pe()[:, :, :fh, :fw]

        low_res, ious, _ = self.model.mask_decoder(
            image_embeddings=self.features,
            image_pe=pe,
            sparse_prompt_embeddings=sparse_e,
            dense_prompt_embeddings=dense_e,
            multimask_output=multimask_output,
        )

        masks = self.model.postprocess_masks(low_res, self.input_size, self.original_size)
        th, tw = self.actual_tile_size
        masks = masks[:, :, :th, :tw]
        if not return_logits:
            masks = masks > self.model.mask_threshold
        return masks, ious, low_res


# ═══════════════════════════════════════════════════════════════
# AMG (Automatic Mask Generation)
# ═══════════════════════════════════════════════════════════════

class OnnxAutomaticMaskGenerator:
    """AMG with ONNX encoder + ONNX decoder, mirrors run.py's run_amg settings."""

    def __init__(
        self,
        predictor: OnnxSamPredictor,
        points_per_side: int = 32,
        points_per_batch: int = 64,
        pred_iou_thresh: float = 0.5,
        stability_score_thresh: float = 0.7,
        stability_score_offset: float = 1.0,
        box_nms_thresh: float = 0.9,
        crop_n_layers: int = 1,
        crop_nms_thresh: float = 0.7,
        crop_overlap_ratio: float = 512 / 1500,
        crop_n_points_downscale_factor: int = 2,
        min_mask_region_area: int = 100,
    ):
        self.predictor = predictor
        self.points_per_batch = points_per_batch
        self.pred_iou_thresh = pred_iou_thresh
        self.stability_score_thresh = stability_score_thresh
        self.stability_score_offset = stability_score_offset
        self.box_nms_thresh = box_nms_thresh
        self.crop_n_layers = crop_n_layers
        self.crop_nms_thresh = crop_nms_thresh
        self.crop_overlap_ratio = crop_overlap_ratio
        self.crop_n_points_downscale_factor = crop_n_points_downscale_factor
        self.min_mask_region_area = min_mask_region_area
        self.point_grids = build_all_layer_point_grids(
            points_per_side, crop_n_layers, crop_n_points_downscale_factor
        )

    def generate(self, image: np.ndarray):
        """Generate masks for one image (one tile). Returns list of mask dicts."""
        mask_data = self._generate_masks(image)
        if self.min_mask_region_area > 0:
            mask_data = self._postprocess_small_regions(
                mask_data, self.min_mask_region_area,
                max(self.box_nms_thresh, self.crop_nms_thresh),
            )
        mask_data["segmentations"] = [rle_to_mask(rle) for rle in mask_data["rles"]]

        anns = []
        for idx in range(len(mask_data["segmentations"])):
            ann = {
                "segmentation": mask_data["segmentations"][idx],
                "area": area_from_rle(mask_data["rles"][idx]),
                "bbox": box_xyxy_to_xywh(mask_data["boxes"][idx]).tolist(),
                "predicted_iou": mask_data["iou_preds"][idx].item(),
                "point_coords": [mask_data["points"][idx].tolist()],
                "stability_score": mask_data["stability_score"][idx].item(),
                "crop_box": box_xyxy_to_xywh(mask_data["crop_boxes"][idx]).tolist(),
            }
            anns.append(ann)
        return anns

    def _generate_masks(self, image: np.ndarray) -> MaskData:
        orig_size = image.shape[:2]
        crop_boxes, layer_idxs = generate_crop_boxes(
            orig_size, self.crop_n_layers, self.crop_overlap_ratio
        )
        data = MaskData()
        for crop_box, layer_idx in zip(crop_boxes, layer_idxs):
            crop_data = self._process_crop(image, crop_box, layer_idx, orig_size)
            data.cat(crop_data)
        if len(crop_boxes) > 1:
            scores = 1 / box_area(data["crop_boxes"])
            scores = scores.to(data["boxes"].device)
            keep_by_nms = batched_nms(
                data["boxes"].float(), scores,
                torch.zeros_like(data["boxes"][:, 0]),
                iou_threshold=self.crop_nms_thresh,
            )
            data.filter(keep_by_nms)
        data.to_numpy()
        return data

    def _process_crop(self, image, crop_box, crop_layer_idx, orig_size) -> MaskData:
        x0, y0, x1, y1 = crop_box
        cropped_im = image[y0:y1, x0:x1, :]
        cropped_im_size = cropped_im.shape[:2]
        self.predictor.set_image(cropped_im)

        points_scale = np.array(cropped_im_size)[None, ::-1]
        points_for_image = self.point_grids[crop_layer_idx] * points_scale

        data = MaskData()
        for (points,) in batch_iterator(self.points_per_batch, points_for_image):
            batch_data = self._process_batch(points, cropped_im_size, crop_box, orig_size)
            data.cat(batch_data)
            del batch_data
        self.predictor.reset_image()

        keep_by_nms = batched_nms(
            data["boxes"].float(),
            data["iou_preds"],
            torch.zeros_like(data["boxes"][:, 0]),
            iou_threshold=self.box_nms_thresh,
        )
        data.filter(keep_by_nms)

        data["boxes"] = uncrop_boxes_xyxy(data["boxes"], crop_box)
        data["points"] = uncrop_points(data["points"], crop_box)
        data["crop_boxes"] = torch.tensor([crop_box for _ in range(len(data["rles"]))])
        return data

    def _process_batch(self, points, im_size, crop_box, orig_size) -> MaskData:
        orig_h, orig_w = orig_size
        transformed_points = self.predictor.transform.apply_coords(points, im_size)
        in_points = torch.as_tensor(transformed_points, device=self.predictor.device)
        in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=in_points.device)
        masks, iou_preds, _ = self.predictor.predict_torch(
            in_points[:, None, :], in_labels[:, None],
            multimask_output=True, return_logits=True,
        )

        candidate_count = masks.shape[1]
        flat_masks = masks.detach().flatten(0, 1)
        flat_iou_preds = iou_preds.detach().flatten(0, 1)
        flat_points = torch.as_tensor(
            points.repeat(candidate_count, axis=0)
        )
        if DROP_LARGEST_MULTIMASK and candidate_count > 1:
            candidate_areas = (
                masks > self.predictor.model.mask_threshold
            ).flatten(2).sum(-1)
            keep_indices = []
            keep_count = max(
                1,
                min(KEEP_MULTIMASK_COUNT, candidate_count - 1),
            )
            for batch_index in range(masks.shape[0]):
                order = candidate_areas[batch_index].argsort()
                keep_indices.extend(
                    (
                        batch_index * candidate_count
                        + order[:keep_count]
                    ).tolist()
                )
            keep_indices = torch.as_tensor(
                keep_indices,
                dtype=torch.long,
            )
            flat_masks = flat_masks[keep_indices.to(flat_masks.device)]
            flat_iou_preds = flat_iou_preds[
                keep_indices.to(flat_iou_preds.device)
            ]
            flat_points = flat_points[keep_indices]

        data = MaskData(
            masks=flat_masks,
            iou_preds=flat_iou_preds,
            points=flat_points,
        )
        del masks

        if self.pred_iou_thresh > 0.0:
            data.filter(data["iou_preds"] > self.pred_iou_thresh)

        data["stability_score"] = calculate_stability_score(
            data["masks"], self.predictor.model.mask_threshold, self.stability_score_offset
        )
        if self.stability_score_thresh > 0.0:
            data.filter(data["stability_score"] >= self.stability_score_thresh)

        data["masks"] = data["masks"] > self.predictor.model.mask_threshold
        data["boxes"] = batched_mask_to_box(data["masks"])
        keep_mask = ~is_box_near_crop_edge(
            data["boxes"], crop_box, [0, 0, orig_w, orig_h]
        )
        if not torch.all(keep_mask):
            data.filter(keep_mask)

        data["masks"] = uncrop_masks(data["masks"], crop_box, orig_h, orig_w)
        data["rles"] = mask_to_rle_pytorch(data["masks"])
        del data["masks"]
        return data

    @staticmethod
    def _postprocess_small_regions(mask_data, min_area, nms_thresh) -> MaskData:
        if len(mask_data["rles"]) == 0:
            return mask_data
        new_masks, scores = [], []
        for rle in mask_data["rles"]:
            mask = rle_to_mask(rle)
            mask, changed = remove_small_regions(mask, min_area, mode="holes")
            unchanged = not changed
            mask, changed = remove_small_regions(mask, min_area, mode="islands")
            unchanged = unchanged and not changed
            new_masks.append(torch.as_tensor(mask).unsqueeze(0))
            scores.append(float(unchanged))
        masks = torch.cat(new_masks, dim=0)
        boxes = batched_mask_to_box(masks)
        keep_by_nms = batched_nms(
            boxes.float(), torch.as_tensor(scores),
            torch.zeros_like(boxes[:, 0]), iou_threshold=nms_thresh,
        )
        for i_mask in keep_by_nms:
            if scores[i_mask] == 0.0:
                mask_torch = masks[i_mask].unsqueeze(0)
                mask_data["rles"][i_mask] = mask_to_rle_pytorch(mask_torch)[0]
                mask_data["boxes"][i_mask] = boxes[i_mask]
        mask_data.filter(keep_by_nms)
        return mask_data


# ═══════════════════════════════════════════════════════════════
#


def read_geotiff(tif_path):
    import rasterio
    with rasterio.open(tif_path) as ds:
        crs = ds.crs
        transform = ds.transform
        w, h = ds.width, ds.height
        count = ds.count

        if count >= 3:
            data = ds.read([1, 2, 3])
        elif count == 1:
            d = ds.read(1)
            data = np.stack([d, d, d])
        else:
            data = ds.read(list(range(1, count + 1)))
            if data.shape[0] == 2:
                data = np.concatenate([data, np.zeros((1, h, w), dtype=data.dtype)])

        data = np.moveaxis(data, 0, -1)
        if data.dtype != np.uint8:
            d = data.astype(np.float64)
            dmin, dmax = d.min(), d.max()
            data = ((d - dmin) / (dmax - dmin + 1e-8) * 255).astype(np.uint8) if dmax > dmin else d.astype(np.uint8)
        if data.ndim == 2:
            data = np.stack([data]*3, axis=-1)
        elif data.shape[2] > 3:
            data = data[:, :, :3]

    return data, {"crs": crs, "transform": transform, "width": w, "height": h}


def write_geotiff(path, seg_map, geo_info):
    import rasterio
    h, w = seg_map.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w,
                       count=1, dtype=seg_map.dtype,
                       crs=geo_info["crs"], transform=geo_info["transform"],
                       compress="lzw") as dst:
        dst.write(seg_map, 1)


# ═══════════════════════════════════════════════════════════════
# 保存
# ═══════════════════════════════════════════════════════════════

def save_output(output_root, stem, full_seg, geo_info, elapsed, features=None):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 只输出 GeoTIFF（带地理参考）
    if geo_info:
        write_geotiff(str(output_root / f"{stem}_segmentation.tif"), full_seg.astype(np.int32), geo_info)

    # ONNX encoder 生成的特征图，名称与匹模图对应
    if features is not None:
        np.save(str(output_root / f"{stem}_features.npy"), features)

    n_masks = len(np.unique(full_seg[full_seg >= 0]))
    uncovered = int((full_seg == -1).sum())
    total = int(full_seg.size)
    coverage = 1.0 - uncovered / total if total else 0.0

    print(f"\n{'='*55}")
    print(f"  完成: {n_masks} masks, coverage={coverage:.4%}, {elapsed:.1f}s")
    print(f"{'='*55}")
    return {"masks": int(n_masks), "coverage_ratio": float(coverage)}


def load_progress(output_root):
    p = Path(output_root) / "progress.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return set(json.load(f).get("done", []))
        except Exception:
            return set()
    return set()


def save_progress(output_root, done):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "progress.json", "w", encoding="utf-8") as f:
        json.dump({"done": sorted(done)}, f, ensure_ascii=False, indent=2)


def process_one_tif(generator, tif_path, output_root, verbose=False):
    t0 = time.time()
    print(f"Reading: {tif_path}")
    image_rgb, geo_info = read_geotiff(str(tif_path))
    h, w = image_rgb.shape[:2]
    print(f"Image: {w} x {h}")

    if not np.any(image_rgb):
        full_seg = np.full((h, w), -1, dtype=np.int32)
        features = (
            np.zeros((1, 256, 64, 64), dtype=np.float32)
            if SAVE_FEATURES else None
        )
        save_output(
            output_root,
            tif_path.stem,
            full_seg,
            geo_info,
            time.time() - t0,
            features=features,
        )
        print(f"  [{tif_path.stem}] no-data tile, skipped AMG")
        return 0

    generator.predictor.capture_features = SAVE_FEATURES
    masks = generator.generate(image_rgb)
    features = (
        generator.predictor.captured_features
        if SAVE_FEATURES else None
    )
    if USE_DEOVERLAP:
        masks = deoverlap_masks(masks, image_rgb.shape[:2])

    full_seg = np.full((h, w), -1, dtype=np.int32)
    for i, m in enumerate(masks):
        seg = m["segmentation"].astype(bool)
        if seg.any():
            full_seg[seg] = i

    save_output(output_root, tif_path.stem, full_seg, geo_info, time.time() - t0, features=features)
    if verbose:
        print(f"  [{tif_path.stem}] masks={len(masks)}")
    return len(masks)


def main():
    input_dir = Path(INPUT_DIR)
    output_root = Path(OUTPUT_ROOT)

    if not input_dir.is_dir():
        print(f"[\u9519\u8bef] \u8f93\u5165\u76ee\u5f55\u4e0d\u5b58\u5728: {input_dir}")
        return

    tif_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )
    if not tif_files:
        print(f"[\u9519\u8bef] \u76ee\u5f55\u4e0b\u6ca1\u6709 tif \u6587\u4ef6: {input_dir}")
        return

    done = load_progress(output_root) if SAVE_PROGRESS else set()
    pending = [
        p for p in tif_files
        if p.stem not in done
        or not (output_root / f"{p.stem}_segmentation.tif").exists()
    ]
    print(f"[\u72b6\u6001] \u5171 {len(tif_files)} \u4e2a tif，\u5df2\u5b8c\u6210 {len(done)}，\u5f85\u5904\u7406 {len(pending)}")

    if not pending:
        print("[\u72b6\u6001] \u5168\u90e8\u5df2\u5b8c\u6210\uff0c\u76f4\u63a5\u9000\u51fa")
        return

    print(f"Loading SAM: {CHECKPOINT}")
    sam = sam_model_registry["vit_h"](checkpoint=str(CHECKPOINT))
    sam.eval()
    print(f"Loading ONNX encoder: {ONNX_ENCODER}")
    predictor = OnnxSamPredictor(sam, str(ONNX_ENCODER), str(ONNX_DECODER), device=DEVICE)
    generator = OnnxAutomaticMaskGenerator(
        predictor,
        points_per_side=POINTS_PER_SIDE,
        points_per_batch=POINTS_PER_BATCH,
        pred_iou_thresh=IOU_THRESH,
        stability_score_thresh=STABILITY_THRESH,
        box_nms_thresh=BOX_NMS_THRESH,
        crop_n_layers=CROP_N_LAYERS,
        min_mask_region_area=MIN_MASK_REGION_AREA,
    )

    for tif_path in tqdm(pending, desc="Processing TIFFs"):
        try:
            n = process_one_tif(generator, tif_path, output_root, verbose=True)
            done.add(tif_path.stem)
            if SAVE_PROGRESS:
                save_progress(output_root, done)
            print(f"  [{tif_path.name}] masks={n}")
        except Exception as e:
            print(f"[\u9519\u8bef] {tif_path.name} \u5904\u7406\u5931\u8d25: {e}")
            print("[\u63d0\u793a] \u91cd\u8dd1\u4f1a\u8df3\u8fc7\u5df2\u5b8c\u6210\u6587\u4ef6\uff0c\u7ee7\u7eed\u5904\u7406\u5269\u4f59\u6587\u4ef6")
        finally:
            torch.cuda.empty_cache()

    print(f"\n[\u5b8c\u6210] {len(done)}/{len(tif_files)}")


if __name__ == "__main__":
    main()
