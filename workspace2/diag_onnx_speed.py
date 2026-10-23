import os
import sys
import time

import numpy as np
import onnxruntime as ort

project_root = r"E:\code_python\orbook\segment-anything"
sys.path.insert(0, project_root)

CHECKPOINT = os.path.join(project_root, "sam_vit_h_4b8939.pth")
ENC = os.path.join(project_root, "sam_vit_h_encoder.onnx")
DEC = os.path.join(project_root, "sam_vit_h_decoder.onnx")

PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

print("Loading SAM + ONNX sessions...")
opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
enc = ort.InferenceSession(
    ENC, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
dec = ort.InferenceSession(
    DEC, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
print("  providers:", enc.get_providers())

img = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
th, tw = img.shape[:2]

padded = np.zeros((1024, 1024, 3), dtype=np.float32)
padded[:th, :tw] = img.astype(np.float32)
padded = np.transpose((padded - PIXEL_MEAN) / PIXEL_STD, (2, 0, 1))[np.newaxis, ...]

t0 = time.time()
for _ in range(3):
    feats = enc.run(None, {"input": padded.astype(np.float32)})[0]
t_enc = (time.time() - t0) / 3
print(f"encoder: {t_enc*1000:.1f} ms / tile")

feat = np.zeros((1, 256, 64, 64), dtype=np.float32)
feat[:, :, : th // 16, : tw // 16] = feats[:, :, : th // 16, : tw // 16]
mask_in = np.zeros((1, 1, 256, 256), dtype=np.float32)

pts64 = np.random.rand(64, 1, 2).astype(np.float32) * 1024
lbl64 = np.ones((64, 1), dtype=np.int32)
t0 = time.time()
for _ in range(3):
    dec.run(
        None,
        {
            "image_embeddings": feat,
            "point_coords": pts64,
            "point_labels": lbl64,
            "mask_input": mask_in,
        },
    )
t_dec_batch = (time.time() - t0) / 3
print(f"decoder batch=64: {t_dec_batch*1000:.1f} ms / call")

pts1 = np.random.rand(1, 1, 2).astype(np.float32) * 1024
lbl1 = np.ones((1, 1), dtype=np.int32)
t0 = time.time()
for _ in range(8):
    dec.run(
        None,
        {
            "image_embeddings": feat,
            "point_coords": pts1,
            "point_labels": lbl1,
            "mask_input": mask_in,
        },
    )
t_dec1 = (time.time() - t0) / 8
print(f"decoder batch=1: {t_dec1*1000:.1f} ms / call")

n_calls = 16 + 4 * 4
est = n_calls * t_dec_batch + 5 * t_enc
print(f"\nest per tile (5 crops, batch64): {est/1000:.1f} s")
est_serial = 5 * t_enc + 2048 * t_dec1
print(f"est per tile if decoder serialized per point: {est_serial/1000:.1f} s")
