"""
export_onnx_encoder.py
将 SAM ViT-H 的图像编码器导出为 ONNX 格式。
模型权重 > 2GB，用一个外部数据文件存储。
"""
import os
import sys
import torch
import onnx

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from segment_anything import sam_model_registry

CHECKPOINT = os.path.join(project_root, "sam_vit_h_4b8939.pth")
EXPORT_DIR = os.path.join(project_root, "onnx_export")
OUTPUT_ONNX = os.path.join(project_root, "sam_vit_h_encoder.onnx")
DATA_FILE = "sam_vit_h_encoder_data.bin"
TILE_SIZE = 1024


def export_encoder():
    print(f"Loading SAM ViT-H from: {CHECKPOINT}")
    sam = sam_model_registry["vit_h"](checkpoint=CHECKPOINT)
    sam.eval()
    image_encoder = sam.image_encoder.cpu()

    dummy_input = torch.randn(1, 3, TILE_SIZE, TILE_SIZE)
    print(f"Dummy input shape: {dummy_input.shape}")

    # 导出到临时目录，Tensor 会以外部文件形式存放（因为模型 > 2GB）
    os.makedirs(EXPORT_DIR, exist_ok=True)
    tmp_onnx = os.path.join(EXPORT_DIR, "model.onnx")
    print(f"Tracing image encoder to: {tmp_onnx}")
    torch.onnx.export(
        image_encoder, dummy_input, tmp_onnx,
        input_names=["input"],
        output_names=["image_embeddings"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "image_embeddings": {0: "batch"}},
        export_params=True,
        do_constant_folding=True,
    )

    # 用 onnx.load(load_external_data=True) 把所有外部数据读入内存
    print("Loading all external data into memory (this may take a moment)...")
    model = onnx.load(tmp_onnx, load_external_data=True)

    # 存为一个 .onnx + 一个 .data 文件
    print(f"Saving consolidated model...")
    if os.path.exists(OUTPUT_ONNX):
        os.remove(OUTPUT_ONNX)
    data_path = OUTPUT_ONNX + ".data"
    if os.path.exists(data_path):
        os.remove(data_path)

    onnx.save_model(
        model, OUTPUT_ONNX,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=os.path.basename(data_path),
        size_threshold=32,
    )

    # 清理临时目录
    import shutil
    shutil.rmtree(EXPORT_DIR)
    print("Cleaned up temp files.")

    size_onnx = os.path.getsize(OUTPUT_ONNX) / (1024 * 1024)
    size_data = os.path.getsize(data_path) / (1024 * 1024)
    print(f"\nONNX model: {OUTPUT_ONNX} ({size_onnx:.1f} MB)")
    print(f"External data: {data_path} ({size_data:.1f} MB)")
    print(f"Total: {size_onnx + size_data:.1f} MB")

    # 验证
    print("\nVerifying ONNX model...")
    import onnxruntime as ort
    session = ort.InferenceSession(
        OUTPUT_ONNX,
        providers=["CPUExecutionProvider"],
    )
    test_input = torch.randn(1, 3, TILE_SIZE, TILE_SIZE).numpy().astype("float32")
    result = session.run(None, {"input": test_input})
    print(f"Output shape: {result[0].shape}")
    print("Verification passed!")


if __name__ == "__main__":
    export_encoder()
