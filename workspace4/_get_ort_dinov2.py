import torch
import torch.onnx


class DINOv2PatchTokens(torch.nn.Module):
    """Return patch tokens only, excluding the CLS token."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, masks=None):
        tokens = self.model.forward_features(x, masks)
        return tokens["x_norm_patchtokens"]


model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
model.eval()

wrapped = DINOv2PatchTokens(model).eval()

dummy_input = torch.randn(1, 3, 518, 518)
dummy_masks = torch.zeros((1, 37 * 37), dtype=torch.bool)

onnx_model_path = "dinov2_vitl14_patch.onnx"
torch.onnx.export(
    wrapped,
    (dummy_input, dummy_masks),
    onnx_model_path,
    input_names=["input", "masks"],
    output_names=["patch_tokens"],
    opset_version=14,
    do_constant_folding=True,
)
print(f"Patch-token model exported to {onnx_model_path}")
