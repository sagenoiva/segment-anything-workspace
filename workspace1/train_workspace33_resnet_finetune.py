#!/usr/bin/env python
"""Fine-tune ResNet50 on AMG mask crops with optional HSI fusion."""

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

from build_field2_sam_multilevel_features import read_sam_rgb
from train_field2_amg_hsi_improved import class_weights, set_seed
from train_field2_mlp import (
    Standardizer,
    multiclass_metrics,
    save_confusion_matrix,
)
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_ROOT = Path(r"workspace33_clean_12class")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(DEFAULT_ROOT / "dataset" / "multilevel_features.npz"),
    )
    parser.add_argument(
        "--split-indices",
        default=str(DEFAULT_ROOT / "model" / "split_indices.npz"),
    )
    parser.add_argument("--tile-dir", default=r"output\band4_10m")
    parser.add_argument(
        "--segmentation-dir",
        default=r"output_mask\band4_10m",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "resnet50_finetuned_hsi"),
    )
    parser.add_argument(
        "--hsi-mode",
        choices=["none", "separate"],
        default="separate",
    )
    parser.add_argument(
        "--train-scope",
        choices=["layer4", "all"],
        default="layer4",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class MaskCropDataset(Dataset):
    def __init__(
        self,
        indices,
        labels,
        soft_labels,
        hsi_features,
        mask_ids,
        tile_indices,
        tile_names,
        tile_dir,
        segmentation_dir,
        training,
        image_size,
    ):
        self.indices = indices.astype(np.int64)
        self.labels = labels
        self.soft_labels = soft_labels
        self.hsi_features = hsi_features
        self.mask_ids = mask_ids
        self.tile_indices = tile_indices
        self.tile_names = tile_names
        self.tile_dir = Path(tile_dir)
        self.segmentation_dir = Path(segmentation_dir)
        self.training = training
        self.image_size = image_size
        self.tile_cache = {}

    def __len__(self):
        return len(self.indices)

    def load_tile(self, tile_index):
        if tile_index not in self.tile_cache:
            tile_name = self.tile_names[tile_index]
            image, image_crs, image_transform, height, width = read_sam_rgb(
                self.tile_dir / f"{tile_name}.tif"
            )
            with rasterio.open(
                self.segmentation_dir
                / f"{tile_name}_segmentation.tif"
            ) as source:
                segmentation = source.read(1)
                if source.crs != image_crs:
                    raise ValueError(f"{tile_name}: CRS mismatch")
                if (source.height, source.width) != (height, width):
                    raise ValueError(f"{tile_name}: shape mismatch")
                if source.transform != image_transform:
                    raise ValueError(f"{tile_name}: transform mismatch")
            self.tile_cache[tile_index] = (image, segmentation)
        return self.tile_cache[tile_index]

    @staticmethod
    def square_crop(image, mask):
        rows, cols = np.nonzero(mask)
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        x0, x1 = int(cols.min()), int(cols.max()) + 1
        side = max(y1 - y0, x1 - x0)
        side = max(16, int(round(side * 1.15)))
        center_y = (y0 + y1) // 2
        center_x = (x0 + x1) // 2
        crop_y0 = center_y - side // 2
        crop_x0 = center_x - side // 2
        crop_y1 = crop_y0 + side
        crop_x1 = crop_x0 + side
        pad_top = max(0, -crop_y0)
        pad_left = max(0, -crop_x0)
        pad_bottom = max(0, crop_y1 - image.shape[0])
        pad_right = max(0, crop_x1 - image.shape[1])
        if any((pad_top, pad_left, pad_bottom, pad_right)):
            image = np.pad(
                image,
                (
                    (pad_top, pad_bottom),
                    (pad_left, pad_right),
                    (0, 0),
                ),
                mode="constant",
            )
            mask = np.pad(
                mask,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
            )
            crop_y0 += pad_top
            crop_x0 += pad_left
            crop_y1 += pad_top
            crop_x1 += pad_left
        image_crop = image[
            crop_y0:crop_y1,
            crop_x0:crop_x1,
        ].copy()
        mask_crop = mask[
            crop_y0:crop_y1,
            crop_x0:crop_x1,
        ].copy()
        image_crop[~mask_crop] = 0
        return image_crop

    def __getitem__(self, position):
        index = int(self.indices[position])
        tile_index = int(self.tile_indices[index])
        mask_id = int(self.mask_ids[index])
        image, segmentation = self.load_tile(tile_index)
        mask = segmentation == mask_id
        if not mask.any():
            raise ValueError(f"missing mask {mask_id}")
        crop = self.square_crop(image, mask)
        tensor = torch.from_numpy(crop.transpose(2, 0, 1)).float()
        tensor = functional.interpolate(
            tensor.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )[0]
        if self.training:
            if random.random() < 0.5:
                tensor = torch.flip(tensor, dims=(2,))
            if random.random() < 0.5:
                tensor = torch.flip(tensor, dims=(1,))
        tensor = (tensor / 255.0 - MEAN) / STD
        return {
            "image": tensor,
            "hsi": torch.from_numpy(self.hsi_features[index]),
            "label": int(self.labels[index]),
            "soft_label": torch.from_numpy(self.soft_labels[index]),
            "sample_index": index,
        }


class FineTuneResNet(nn.Module):
    def __init__(self, num_classes, hsi_mode):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        self.layer4 = backbone.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        for parameter in self.stem.parameters():
            parameter.requires_grad = False
        self.hsi_mode = hsi_mode
        self.hsi_branch = (
            nn.Sequential(
                nn.Linear(144, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.GELU(),
            )
            if hsi_mode == "separate"
            else None
        )
        input_dim = 2048 + (128 if hsi_mode == "separate" else 0)
        self.head = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, hsi):
        with torch.no_grad():
            features = self.stem(image)
        features = self.layer4(features)
        features = self.pool(features).flatten(1)
        if self.hsi_mode == "separate":
            features = torch.cat([features, self.hsi_branch(hsi)], dim=1)
        return self.head(features)


def evaluate(model, loader, device, class_values, amp_enabled):
    model.eval()
    predictions = []
    probabilities = []
    sample_indices = []
    with torch.no_grad():
        for batch in loader:
            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                logits = model(
                    batch["image"].to(device),
                    batch["hsi"].to(device),
                )
            probability = torch.softmax(logits, dim=1).cpu().numpy()
            probabilities.append(probability)
            predictions.extend(probability.argmax(axis=1).tolist())
            sample_indices.extend(batch["sample_index"].tolist())
    probabilities = np.concatenate(probabilities)
    predictions = np.asarray(predictions, dtype=np.int64)
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    return predictions, probabilities, sample_indices


def ordered_metrics(
    indices,
    labels,
    predictions,
    sample_indices,
    class_values,
):
    position_by_sample = {
        int(sample): position for position, sample in enumerate(indices)
    }
    ordered = np.zeros(len(indices), dtype=np.int64)
    for row, sample in enumerate(sample_indices):
        ordered[position_by_sample[int(sample)]] = predictions[row]
    return multiclass_metrics(labels[indices], ordered, class_values), ordered


def save_curve(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history])
    axes[0].set_title("Fine-tuned ResNet50 loss")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history])
    axes[1].plot(
        epochs,
        [row["val_balanced_accuracy"] for row in history],
    )
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(["accuracy", "balanced accuracy", "macro-F1"])
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    data = np.load(args.data)
    split = np.load(args.split_indices)
    raw_categories = data["labels"].astype(np.int64)
    soft_labels = data["soft_labels"].astype(np.float32)
    group_ids = data["group_ids"].astype(np.int64)
    mask_ids = data["mask_ids"].astype(np.int64)
    tile_indices = data["tile_indices"].astype(np.int64)
    tile_names = [str(value) for value in data["tile_names"].tolist()]
    class_values = [
        int(value) for value in data["class_values"].tolist()
    ]
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    labels = np.asarray(
        [class_to_index[int(value)] for value in raw_categories],
        dtype=np.int64,
    )
    hsi_features = data["features"][:, -144:].astype(np.float32)
    train_indices = split["train"].astype(np.int64)
    validation_indices = split["validation"].astype(np.int64)
    test_indices = split["test"].astype(np.int64)
    hsi_standardizer = Standardizer.fit(hsi_features[train_indices])
    hsi_features = np.clip(
        hsi_standardizer.transform(hsi_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    datasets = {
        "training": MaskCropDataset(
            train_indices,
            labels,
            soft_labels,
            hsi_features,
            mask_ids,
            tile_indices,
            tile_names,
            args.tile_dir,
            args.segmentation_dir,
            True,
            args.image_size,
        ),
        "validation": MaskCropDataset(
            validation_indices,
            labels,
            soft_labels,
            hsi_features,
            mask_ids,
            tile_indices,
            tile_names,
            args.tile_dir,
            args.segmentation_dir,
            False,
            args.image_size,
        ),
        "test": MaskCropDataset(
            test_indices,
            labels,
            soft_labels,
            hsi_features,
            mask_ids,
            tile_indices,
            tile_names,
            args.tile_dir,
            args.segmentation_dir,
            False,
            args.image_size,
        ),
    }
    loaders = {
        "training": DataLoader(
            datasets["training"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed),
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        ),
    }
    model = FineTuneResNet(
        len(class_values),
        args.hsi_mode,
    ).to(device)
    if args.train_scope == "all":
        for parameter in model.stem.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [
                        *model.stem.parameters(),
                        *model.layer4.parameters(),
                    ],
                    "lr": 1e-5,
                },
                {
                    "params": [
                        parameter
                        for name, parameter in model.named_parameters()
                        if not name.startswith("stem.")
                        and not name.startswith("layer4.")
                    ],
                    "lr": 1e-4,
                },
            ],
            weight_decay=1.5e-2,
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.layer4.parameters(),
                    "lr": 2e-5,
                },
                {
                    "params": [
                        parameter
                        for name, parameter in model.named_parameters()
                        if not name.startswith("stem.")
                        and not name.startswith("layer4.")
                    ],
                    "lr": 2e-4,
                },
            ],
            weight_decay=1.5e-2,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-6,
    )
    weights = class_weights(
        labels[train_indices],
        len(class_values),
        power=0.70,
        cap=6.0,
    )
    focal_alpha = torch.sqrt(weights)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=weights,
        focal_alpha=focal_alpha,
    ).to(device)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_enabled,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "trainable_parameters": int(
                    sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                ),
                "hsi_mode": args.hsi_mode,
                "train_scope": args.train_scope,
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    best_loss = float("inf")
    stale = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        if args.train_scope == "layer4":
            model.stem.eval()
        loss_sum = 0.0
        sample_count = 0
        for batch in loaders["training"]:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                logits = model(
                    batch["image"].to(device),
                    batch["hsi"].to(device),
                )
                loss = criterion(
                    logits,
                    batch["soft_label"].to(device),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                5.0,
            )
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(batch["label"])
            sample_count += len(batch["label"])
        scheduler.step()
        predictions, probabilities, sample_indices = evaluate(
            model,
            loaders["validation"],
            device,
            class_values,
            amp_enabled,
        )
        metrics, _ = ordered_metrics(
            validation_indices,
            labels,
            predictions,
            sample_indices,
            class_values,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_loss = row["train_loss"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 2 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_bal={metrics['balanced_accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    results = {}
    for name, indices in (
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        predictions, probabilities, sample_indices = evaluate(
            model,
            loaders[name],
            device,
            class_values,
            amp_enabled,
        )
        metrics, ordered = ordered_metrics(
            indices,
            labels,
            predictions,
            sample_indices,
            class_values,
        )
        results[name] = metrics
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            class_values,
            out_dir / f"{name}_confusion_matrix.png",
        )
        with (out_dir / f"{name}_per_class.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["category", "precision", "recall", "f1", "support"]
            )
            for value in class_values:
                item = metrics["per_class"][str(value)]
                writer.writerow(
                    [
                        value,
                        item["precision"],
                        item["recall"],
                        item["f1"],
                        item["support"],
                    ]
                )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "finetuned_resnet50",
            "hsi_mode": args.hsi_mode,
            "train_scope": args.train_scope,
            "num_classes": len(class_values),
            "class_values": class_values,
            "hsi_standardizer_mean": hsi_standardizer.mean,
            "hsi_standardizer_scale": hsi_standardizer.scale,
            "best_epoch": best_epoch,
        },
        out_dir / "resnet50_finetuned.pt",
    )
    save_curve(history, out_dir / "loss_accuracy.png")
    summary = {
        "architecture": "finetuned_resnet50",
        "hsi_mode": args.hsi_mode,
        "train_scope": args.train_scope,
        "trainable_parameters": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        ),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_train_loss": float(best_loss),
        "metrics": results,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "actual_epochs": len(history),
                "metrics": {
                    name: {
                        "accuracy": value["accuracy"],
                        "balanced_accuracy": value[
                            "balanced_accuracy"
                        ],
                        "macro_f1": value["macro_f1"],
                    }
                    for name, value in results.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
