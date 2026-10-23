#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train a dual-source 2D CNN and vote cell probabilities inside SAM masks."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_field2_mlp import multiclass_metrics, save_confusion_matrix
from train_field2_soft_target_dual_branch import SoftTargetFocalDiceLoss


DEFAULT_VALIDATION_TILES = [
    "tile_r004_c006",
    "tile_r004_c008",
    "tile_r005_c009",
    "tile_r006_c006",
]


class DualSourceCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.sam_projection = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.hsi_projection = nn.Sequential(
            nn.Conv2d(72, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Dropout2d(0.30),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Dropout2d(0.20),
            nn.Conv2d(96, 64, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, sam, hsi):
        return self.fusion(
            torch.cat(
                [self.sam_projection(sam), self.hsi_projection(hsi)],
                dim=1,
            )
        )


class TileDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=r"workspace17_cnn\train_tiles",
    )
    parser.add_argument(
        "--mask-dir",
        default=r"workspace15_final\train_input",
    )
    parser.add_argument(
        "--samples",
        default=r"workspace15_final\train_dataset\samples.csv",
    )
    parser.add_argument(
        "--out-dir",
        default=r"workspace17_cnn\model",
    )
    parser.add_argument(
        "--validation-tiles",
        nargs="+",
        default=DEFAULT_VALIDATION_TILES,
    )
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tile(path, sam_mean, sam_scale, hsi_mean, hsi_scale):
    data = np.load(path)
    sam = (
        data["sam_map"].astype(np.float32) - sam_mean[:, None, None]
    ) / sam_scale[:, None, None]
    hsi = (
        data["hsi_map"].astype(np.float32) - hsi_mean[:, None, None]
    ) / hsi_scale[:, None, None]
    return (
        torch.from_numpy(np.clip(sam, -8.0, 8.0)),
        torch.from_numpy(np.clip(hsi, -8.0, 8.0)),
        torch.from_numpy(data["cell_soft"].astype(np.float32)),
        torch.from_numpy(data["valid_cells"].astype(bool)),
    )


def mask_vote(probabilities, segmentation, mask_id):
    mask = segmentation == mask_id
    active = mask.reshape(64, 8, 64, 8).mean(axis=(1, 3)) > 0
    if not active.any():
        return None
    coverage = mask.reshape(64, 8, 64, 8).mean(axis=(1, 3))
    weights = coverage[active]
    weights = weights / weights.sum()
    pooled = np.sum(
        probabilities[:, active] * weights[None, :],
        axis=1,
    )
    return pooled.astype(np.float32)


def evaluate_masks(
    model,
    validation_items,
    validation_tiles,
    samples,
    class_values,
    mask_dir,
    device,
):
    model.eval()
    class_to_index = {
        value: index for index, value in enumerate(class_values)
    }
    true_values = []
    predicted_values = []
    records = []
    with torch.no_grad():
        for tile_name, item in zip(validation_tiles, validation_items):
            probabilities = torch.softmax(
                model(item[0][None].to(device), item[1][None].to(device)),
                dim=1,
            )[0].cpu().numpy()
            with rasterio.open(
                Path(mask_dir) / f"{tile_name}_segmentation.tif"
            ) as source:
                segmentation = source.read(1)
            for row in samples[tile_name]:
                pooled = mask_vote(
                    probabilities,
                    segmentation,
                    int(row["mask_id"]),
                )
                if pooled is None:
                    continue
                prediction = int(class_values[int(pooled.argmax())])
                truth = int(row["category"])
                true_values.append(class_to_index[truth])
                predicted_values.append(class_to_index[prediction])
                records.append(
                    {
                        "tile": tile_name,
                        "mask_id": int(row["mask_id"]),
                        "true_category": truth,
                        "predicted_category": prediction,
                        "confidence": float(pooled.max()),
                    }
                )
    metrics = multiclass_metrics(
        np.asarray(true_values, dtype=np.int64),
        np.asarray(predicted_values, dtype=np.int64),
        class_values,
    )
    return metrics, records


def main():
    args = parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(
        (data_dir / "summary.json").read_text(encoding="utf-8")
    )
    tile_names = summary["tiles"]
    class_values = [int(value) for value in summary["class_values"]]
    validation_tiles = [
        name for name in args.validation_tiles if name in tile_names
    ]
    training_tiles = [
        name for name in tile_names if name not in validation_tiles
    ]
    if not validation_tiles:
        raise ValueError("no validation tiles found")

    train_arrays = [
        np.load(data_dir / "tiles" / f"{name}.npz")
        for name in training_tiles
    ]
    sam_sum = np.zeros(256, dtype=np.float64)
    sam_sq_sum = np.zeros(256, dtype=np.float64)
    hsi_sum = np.zeros(72, dtype=np.float64)
    hsi_sq_sum = np.zeros(72, dtype=np.float64)
    pixel_count = 0
    hsi_pixel_count = 0
    for array in train_arrays:
        sam = array["sam_map"].astype(np.float64)
        hsi = array["hsi_map"].astype(np.float64)
        sam_sum += sam.sum(axis=(1, 2))
        sam_sq_sum += np.square(sam).sum(axis=(1, 2))
        hsi_valid = array["hsi_valid_cells"].astype(bool)
        hsi_sum += hsi[:, hsi_valid].sum(axis=1)
        hsi_sq_sum += np.square(hsi[:, hsi_valid]).sum(axis=1)
        hsi_pixel_count += int(hsi_valid.sum())
        pixel_count += sam.shape[1] * sam.shape[2]
    sam_mean = (sam_sum / pixel_count).astype(np.float32)
    sam_scale = np.sqrt(
        np.maximum(sam_sq_sum / pixel_count - sam_mean**2, 1e-6)
    ).astype(np.float32)
    hsi_mean = (hsi_sum / hsi_pixel_count).astype(np.float32)
    hsi_scale = np.sqrt(
        np.maximum(
            hsi_sq_sum / hsi_pixel_count - hsi_mean**2,
            1e-6,
        )
    ).astype(np.float32)

    train_items = [
        load_tile(
            data_dir / "tiles" / f"{name}.npz",
            sam_mean,
            sam_scale,
            hsi_mean,
            hsi_scale,
        )
        for name in training_tiles
    ]
    validation_items = [
        load_tile(
            data_dir / "tiles" / f"{name}.npz",
            sam_mean,
            sam_scale,
            hsi_mean,
            hsi_scale,
        )
        for name in validation_tiles
    ]
    label_mass = np.zeros(len(class_values), dtype=np.float64)
    for item in train_items:
        valid = item[3].numpy()
        label_mass += item[2].numpy()[:, valid].sum(axis=1)
    weights = 1.0 / np.power(np.maximum(label_mass, 1.0), 0.70)
    weights /= weights.mean()
    weights = np.clip(weights, 0.5, 6.0)
    class_weight_tensor = torch.tensor(weights, dtype=torch.float32)
    focal_alpha = torch.sqrt(class_weight_tensor)
    focal_alpha /= focal_alpha.mean()
    criterion = SoftTargetFocalDiceLoss(
        class_weights=class_weight_tensor,
        focal_alpha=focal_alpha,
    ).to(args.device)
    model = DualSourceCNN(len(class_values)).to(args.device)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-6,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        TileDataset(train_items),
        batch_size=4,
        shuffle=True,
        generator=generator,
    )
    samples_by_tile = {}
    for row in csv.DictReader(Path(args.samples).open(encoding="utf-8")):
        if row["tile"] in validation_tiles:
            samples_by_tile.setdefault(row["tile"], []).append(row)
    print(
        f"parameters={parameter_count}, train_tiles={len(training_tiles)}, "
        f"validation_tiles={len(validation_tiles)}, "
        f"validation_masks={sum(len(v) for v in samples_by_tile.values())}"
    )

    history = []
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    stale = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        valid_cell_count = 0
        for sam, hsi, targets, valid in loader:
            sam = sam.to(args.device)
            hsi = hsi.to(args.device)
            targets = targets.to(args.device)
            valid = valid.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(sam, hsi)
            flat_logits = logits.permute(0, 2, 3, 1)[valid]
            flat_targets = targets.permute(0, 2, 3, 1)[valid]
            loss = criterion(flat_logits, flat_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count = int(valid.sum())
            loss_sum += float(loss.item()) * count
            valid_cell_count += count
        scheduler.step()
        metrics, _ = evaluate_masks(
            model,
            validation_items,
            validation_tiles,
            samples_by_tile,
            class_values,
            args.mask_dir,
            args.device,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(valid_cell_count, 1),
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        history.append(row)
        score = (metrics["macro_f1"], metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={row['val_accuracy']:.4f} "
                f"val_bal={row['val_balanced_accuracy']:.4f} "
                f"val_f1={row['val_macro_f1']:.4f}"
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    metrics, records = evaluate_masks(
        model,
        validation_items,
        validation_tiles,
        samples_by_tile,
        class_values,
        args.mask_dir,
        args.device,
    )
    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": "dual_source_spatial_cnn",
        "parameter_count": int(parameter_count),
        "class_values": class_values,
        "sam_mean": sam_mean,
        "sam_scale": sam_scale,
        "hsi_mean": hsi_mean,
        "hsi_scale": hsi_scale,
        "feature_clip": [-8.0, 8.0],
        "best_epoch": int(best_epoch),
        "validation_tiles": validation_tiles,
    }
    torch.save(checkpoint, out_dir / "cnn_mask_vote.pt")
    with (out_dir / "validation_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "tile",
                "mask_id",
                "true_category",
                "predicted_category",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(records)
    report = {
        "architecture": "dual_source_spatial_cnn",
        "parameter_count": int(parameter_count),
        "training_tiles": training_tiles,
        "validation_tiles": validation_tiles,
        "validation_masks": len(records),
        "best_epoch": int(best_epoch),
        "actual_epochs": len(history),
        "class_values": class_values,
        "validation_metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_values,
        out_dir / "validation_confusion_matrix.png",
    )
    print(
        json.dumps(
            {
                "parameter_count": int(parameter_count),
                "best_epoch": int(best_epoch),
                "actual_epochs": len(history),
                "validation_accuracy": metrics["accuracy"],
                "validation_balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": metrics["macro_f1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
