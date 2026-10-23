#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
export_onnx_decoder.py
Export SAM's prompt encoder + mask decoder to ONNX.

Output: sam_vit_h_decoder.onnx + sam_vit_h_decoder.onnx.data
"""

import os, sys, shutil
import torch, onnx

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from segment_anything import sam_model_registry

CHECKPOINT = os.path.join(project_root, "sam_vit_h_4b8939.pth")
OUTPUT_ONNX = os.path.join(project_root, "sam_vit_h_decoder.onnx")
EXPORT_DIR = os.path.join(project_root, "onnx_export_decoder")


class SamDecoderWrapper(torch.nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.pe_layer = sam.prompt_encoder.pe_layer
        self.not_a_point_embed = sam.prompt_encoder.not_a_point_embed
        self.point_embeddings = sam.prompt_encoder.point_embeddings
        self.mask_downscaling = sam.prompt_encoder.mask_downscaling
        self.no_mask_embed = sam.prompt_encoder.no_mask_embed
        self.mask_decoder = sam.mask_decoder
        self.image_embedding_size = sam.prompt_encoder.image_embedding_size
        self.input_image_size = sam.prompt_encoder.input_image_size
        self.embed_dim = sam.prompt_encoder.embed_dim

    def _embed_points_safe(self, point_coords, point_labels):
        B, N, _ = point_coords.shape
        device = point_coords.device

        points = point_coords + 0.5

        # Padding point
        pad_pt = torch.zeros(1, 1, 2, device=device).expand(B, 1, 2)
        pad_lbl = -torch.ones(1, 1, device=device, dtype=point_labels.dtype).expand(B, 1)
        points = torch.cat([points, pad_pt], dim=1)       # (B, N+1, 2)
        labels = torch.cat([point_labels, pad_lbl], dim=1) # (B, N+1)

        # Position encoding
        pe = self.pe_layer.forward_with_coords(points, self.input_image_size)  # (B, N+1, 256)

        # Masks: (B, N+1, 1)
        is_valid = (labels != -1).float().unsqueeze(-1)
        is_bg    = (labels == 0).float().unsqueeze(-1)
        is_fg    = (labels == 1).float().unsqueeze(-1)

        # Zero out padding (instead of pe[labels==-1] = 0)
        pe = pe * is_valid

        # Add label embeddings (instead of pe[labels==*] += ...)
        # weight shape (1, 256) -> unsqueeze(0) -> (1, 1, 256)
        bg_add = is_bg * self.not_a_point_embed.weight.unsqueeze(0)
        fg_add = is_fg * self.point_embeddings[1].weight.unsqueeze(0)
        pe = pe + bg_add + fg_add

        return pe  # (B, N+1, 256)

    def forward(self, image_embeddings, point_coords, point_labels, mask_input):
        B = image_embeddings.shape[0]

        sparse_embeddings = self._embed_points_safe(point_coords, point_labels)

        if mask_input is not None:
            dense_embeddings = self.mask_downscaling(mask_input)
        else:
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                B, -1, self.image_embedding_size[0], self.image_embedding_size[1])

        image_pe = self.pe_layer(self.image_embedding_size).unsqueeze(0)  # (1, 256, 64, 64)

        low_res_masks, iou_predictions, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=True,
        )
        return low_res_masks, iou_predictions


def export_decoder():
    print(f"Loading SAM ViT-H from: {CHECKPOINT}")
    sam = sam_model_registry["vit_h"](checkpoint=CHECKPOINT)
    sam.eval()

    wrapper = SamDecoderWrapper(sam).cpu()
    wrapper.eval()

    N = 2
    img_emb = torch.randn(1, 256, 64, 64)
    pts = torch.randn(1, N, 2)
    labels = torch.ones(1, N, dtype=torch.int32)
    mask_in = torch.zeros(1, 1, 256, 256)

    print("Exporting prompt_encoder + mask_decoder to ONNX...")
    os.makedirs(EXPORT_DIR, exist_ok=True)
    tmp = os.path.join(EXPORT_DIR, "decoder_temp.onnx")

    torch.onnx.export(
        wrapper, (img_emb, pts, labels, mask_in), tmp,
        input_names=["image_embeddings", "point_coords", "point_labels", "mask_input"],
        output_names=["masks", "iou_predictions"],
        opset_version=17,
        dynamic_axes={
            "image_embeddings": {0: "batch"},
            "point_coords": {0: "batch", 1: "num_prompts"},
            "point_labels": {0: "batch", 1: "num_prompts"},
            "mask_input": {0: "batch"},
            "masks": {0: "batch"},
            "iou_predictions": {0: "batch"},
        },
        export_params=True,
        do_constant_folding=True,
    )

    print("Consolidating external data...")
    model = onnx.load(tmp, load_external_data=True)
    for p in [OUTPUT_ONNX, OUTPUT_ONNX + ".data"]:
        if os.path.exists(p): os.remove(p)
    onnx.save_model(model, OUTPUT_ONNX, save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=os.path.basename(OUTPUT_ONNX + ".data"), size_threshold=32)
    shutil.rmtree(EXPORT_DIR)

    s1 = os.path.getsize(OUTPUT_ONNX) / (1024*1024)
    s2 = os.path.getsize(OUTPUT_ONNX + ".data") / (1024*1024)
    print(f"ONNX model: {OUTPUT_ONNX} ({s1:.1f} MB)")
    print(f"External data: {OUTPUT_ONNX}.data ({s2:.1f} MB)")

    print("Verifying...")
    import onnxruntime as ort
    sess = ort.InferenceSession(OUTPUT_ONNX, providers=["CPUExecutionProvider"])
    # batch=64 dynamic verification (AMG points_per_batch default)
    img_emb64 = img_emb.repeat(1, 1, 1, 1).numpy().astype("float32")
    pts64 = torch.randn(64, 1, 2).numpy().astype("float32")
    lbl64 = torch.ones(64, 1, dtype=torch.int32).numpy().astype("int32")
    mask64 = torch.zeros(1, 1, 256, 256).numpy().astype("float32")
    r = sess.run(None, {
        "image_embeddings": img_emb64,
        "point_coords": pts64,
        "point_labels": lbl64,
        "mask_input": mask64,
    })
    print(f"Masks shape: {r[0].shape}, IoU shape: {r[1].shape}")
    print("Verification passed!")


if __name__ == "__main__":
    export_decoder()
