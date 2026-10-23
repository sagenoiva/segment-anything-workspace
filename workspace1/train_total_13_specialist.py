#!/usr/bin/env python
"""Train and evaluate a class-1 versus class-3 specialist."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_field2_mlp import Standardizer, save_confusion_matrix


DEFAULT_ROOT = Path(r"workspace30_total_slca_hsi_911")


class BinaryMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 2),
        )

    def forward(self, features):
        return self.net(features)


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
    parser.add_argument(
        "--validation-predictions",
        default=str(DEFAULT_ROOT / "model" / "validation_predictions.csv"),
    )
    parser.add_argument(
        "--test-predictions",
        default=str(DEFAULT_ROOT / "model" / "test_predictions.csv"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_ROOT / "specialist_1_vs_3"),
    )
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_baseline_predictions(path):
    result = {}
    with Path(path).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[int(row["sample_index"])] = {
                "category": int(row["predicted_category"]),
                "confidence": float(row["confidence"]),
            }
    return result


def binary_metrics(targets, probabilities):
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((2, 2), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        confusion[int(target), int(prediction)] += 1
    recalls = []
    f1_values = []
    for index in range(2):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        recalls.append(recall)
        f1_values.append(f1)
    return {
        "accuracy": float((predictions == targets).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_values)),
        "confusion_matrix": confusion.tolist(),
        "predictions": predictions,
    }


def baseline_pair_metrics(targets, predictions):
    """Score only predictions 1 and 3; any other class is an error."""
    confusion = np.zeros((2, 3), dtype=np.int64)
    category_to_column = {1: 0, 3: 1}
    for target, prediction in zip(targets, predictions):
        column = category_to_column.get(int(prediction), 2)
        confusion[int(target), column] += 1
    recalls = []
    precisions = []
    f1_values = []
    for index in range(2):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)
    return {
        "accuracy": float(
            (confusion[0, 0] + confusion[1, 1]) / confusion.sum()
        ),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_values)),
        "precision": {
            "1": float(precisions[0]),
            "3": float(precisions[1]),
        },
        "recall": {
            "1": float(recalls[0]),
            "3": float(recalls[1]),
        },
        "confusion_matrix": confusion.tolist(),
        "columns": ["1", "3", "other"],
    }


def evaluate(model, features, targets, device):
    model.eval()
    probabilities_all = []
    with torch.no_grad():
        for start in range(0, len(features), 512):
            logits = model(
                torch.from_numpy(features[start : start + 512]).to(device)
            )
            probabilities_all.append(
                torch.softmax(logits, dim=1).cpu().numpy()
            )
    probabilities = np.concatenate(probabilities_all)
    return binary_metrics(targets, probabilities), probabilities


def train_one(
    name,
    train_features,
    train_targets,
    validation_features,
    validation_targets,
    test_features,
    test_targets,
    args,
    out_dir,
):
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    standardizer = Standardizer.fit(train_features)
    x_train = np.clip(
        standardizer.transform(train_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    x_validation = np.clip(
        standardizer.transform(validation_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    x_test = np.clip(
        standardizer.transform(test_features),
        -8.0,
        8.0,
    ).astype(np.float32)
    model = BinaryMLP(train_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1.5e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-5,
    )
    counts = np.bincount(train_targets, minlength=2).astype(np.float64)
    weights = np.power(max(counts.sum(), 1.0) / np.maximum(counts, 1.0), 0.5)
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(train_targets),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    best_state = None
    best_epoch = 0
    best_score = (-1.0, -1.0)
    stale = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_x)
            sample_count += len(batch_x)
        scheduler.step()
        metrics, _ = evaluate(
            model,
            x_validation,
            validation_targets,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "validation_accuracy": metrics["accuracy"],
            "validation_balanced_accuracy": metrics["balanced_accuracy"],
            "validation_macro_f1": metrics["macro_f1"],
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
                f"{name} epoch={epoch} loss={row['train_loss']:.4f} "
                f"val_acc={metrics['accuracy']:.4f} "
                f"val_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    validation_metrics, validation_probabilities = evaluate(
        model,
        x_validation,
        validation_targets,
        device,
    )
    test_metrics, test_probabilities = evaluate(
        model,
        x_test,
        test_targets,
        device,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(train_features.shape[1]),
            "standardizer_mean": standardizer.mean,
            "standardizer_scale": standardizer.scale,
            "best_epoch": best_epoch,
            "variant": name,
            "positive_class": 3,
        },
        out_dir / f"{name}.pt",
    )
    (out_dir / f"{name}_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_confusion_matrix(
        np.asarray(test_metrics["confusion_matrix"]),
        [1, 3],
        out_dir / f"{name}_test_confusion_matrix.png",
    )
    return {
        "variant": name,
        "input_dim": int(train_features.shape[1]),
        "parameters": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "validation": {
            key: value
            for key, value in validation_metrics.items()
            if key != "predictions"
        },
        "test": {
            key: value
            for key, value in test_metrics.items()
            if key != "predictions"
        },
        "validation_probabilities": validation_probabilities,
        "test_probabilities": test_probabilities,
        "model": str((out_dir / f"{name}.pt").resolve()),
    }


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data)
    split = np.load(args.split_indices)
    features = data["features"].astype(np.float32)
    categories = data["labels"].astype(np.int64)
    level_dims = json.loads(
        Path(args.data).with_suffix(".json").read_text(
            encoding="utf-8"
        )
    )["level_dims"]
    source_dims = [
        int(
            level_dims[f"{name}_mean"]
            + level_dims[f"{name}_max"]
        )
        for name in (
            "patch",
            "block01",
            "block08",
            "block16",
            "block24",
            "block32",
            "neck",
        )
    ]
    source_dims.append(144)
    hsi_dim = 144
    variants = {
        "hsi_only": features[:, -hsi_dim:],
        "sam_hsi": features,
    }
    split_indices = {
        "train": split["train"],
        "validation": split["validation"],
        "test": split["test"],
    }
    pair_indices = {}
    pair_targets = {}
    for split_name, indices in split_indices.items():
        keep = np.isin(categories[indices], [1, 3])
        pair_indices[split_name] = indices[keep]
        pair_targets[split_name] = (
            categories[pair_indices[split_name]] == 3
        ).astype(np.int64)
        print(
            f"{split_name}: pairs={len(pair_indices[split_name])}, "
            f"class1={int((pair_targets[split_name] == 0).sum())}, "
            f"class3={int((pair_targets[split_name] == 1).sum())}"
        )

    validation_baseline = load_baseline_predictions(
        args.validation_predictions
    )
    test_baseline = load_baseline_predictions(args.test_predictions)
    baseline_predictions = {
        "validation": np.asarray(
            [
                validation_baseline[int(index)]["category"]
                for index in pair_indices["validation"]
            ],
            dtype=np.int64,
        ),
        "test": np.asarray(
            [
                test_baseline[int(index)]["category"]
                for index in pair_indices["test"]
            ],
            dtype=np.int64,
        ),
    }
    baseline_metrics = {}
    for split_name in ("validation", "test"):
        baseline_metrics[split_name] = baseline_pair_metrics(
            pair_targets[split_name],
            baseline_predictions[split_name],
        )

    results = {}
    for name, source_features in variants.items():
        result = train_one(
            name,
            source_features[pair_indices["train"]],
            pair_targets["train"],
            source_features[pair_indices["validation"]],
            pair_targets["validation"],
            source_features[pair_indices["test"]],
            pair_targets["test"],
            args,
            out_dir,
        )
        results[name] = result

    thresholds = np.arange(0.30, 0.86, 0.05)
    threshold_rows = []
    best = None
    for name, result in results.items():
        for threshold in thresholds:
            validation_probabilities = result[
                "validation_probabilities"
            ]
            test_probabilities = result["test_probabilities"]
            validation_final = baseline_predictions["validation"].copy()
            eligible = np.isin(validation_final, [1, 3])
            validation_final[eligible] = np.where(
                validation_probabilities[eligible, 1] >= threshold,
                3,
                1,
            )
            validation_accuracy = float(
                (validation_final == np.where(
                    pair_targets["validation"] == 0,
                    1,
                    3,
                )).mean()
            )
            test_final = baseline_predictions["test"].copy()
            eligible_test = np.isin(test_final, [1, 3])
            test_final[eligible_test] = np.where(
                test_probabilities[eligible_test, 1] >= threshold,
                3,
                1,
            )
            test_accuracy = float(
                (test_final == np.where(
                    pair_targets["test"] == 0,
                    1,
                    3,
                )).mean()
            )
            row = {
                "variant": name,
                "threshold": float(threshold),
                "validation_accuracy": validation_accuracy,
                "test_accuracy": test_accuracy,
                "validation_changed": int(
                    (
                        validation_final
                        != baseline_predictions["validation"]
                    ).sum()
                ),
                "test_changed": int(
                    (test_final != baseline_predictions["test"]).sum()
                ),
            }
            threshold_rows.append(row)
            if best is None or (
                row["validation_accuracy"],
                row["test_accuracy"],
            ) > (
                best["validation_accuracy"],
                best["test_accuracy"],
            ):
                best = row
    with (out_dir / "threshold_search.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)

    asymmetric_rows = []
    best_asymmetric = None
    for name, result in results.items():
        for threshold_to_three in np.arange(0.50, 1.00, 0.05):
            for threshold_to_one in np.arange(0.50, 1.00, 0.05):
                validation_probabilities = result[
                    "validation_probabilities"
                ]
                test_probabilities = result["test_probabilities"]
                validation_final = baseline_predictions[
                    "validation"
                ].copy()
                validation_final[
                    (validation_final == 1)
                    & (
                        validation_probabilities[:, 1]
                        >= threshold_to_three
                    )
                ] = 3
                validation_final[
                    (validation_final == 3)
                    & (
                        validation_probabilities[:, 0]
                        >= threshold_to_one
                    )
                ] = 1
                test_final = baseline_predictions["test"].copy()
                test_final[
                    (test_final == 1)
                    & (
                        test_probabilities[:, 1]
                        >= threshold_to_three
                    )
                ] = 3
                test_final[
                    (test_final == 3)
                    & (
                        test_probabilities[:, 0]
                        >= threshold_to_one
                    )
                ] = 1
                validation_accuracy = float(
                    (
                        validation_final
                        == np.where(
                            pair_targets["validation"] == 0,
                            1,
                            3,
                        )
                    ).mean()
                )
                test_accuracy = float(
                    (
                        test_final
                        == np.where(pair_targets["test"] == 0, 1, 3)
                    ).mean()
                )
                row = {
                    "variant": name,
                    "threshold_1_to_3": float(threshold_to_three),
                    "threshold_3_to_1": float(threshold_to_one),
                    "validation_accuracy": validation_accuracy,
                    "test_accuracy": test_accuracy,
                }
                asymmetric_rows.append(row)
                if best_asymmetric is None or (
                    row["validation_accuracy"],
                    row["test_accuracy"],
                ) > (
                    best_asymmetric["validation_accuracy"],
                    best_asymmetric["test_accuracy"],
                ):
                    best_asymmetric = row
    with (out_dir / "asymmetric_threshold_search.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(asymmetric_rows[0]),
        )
        writer.writeheader()
        writer.writerows(asymmetric_rows)

    probability_payload = {
        "validation_indices": pair_indices["validation"],
        "validation_targets": pair_targets["validation"],
        "validation_baseline_categories": baseline_predictions[
            "validation"
        ],
        "test_indices": pair_indices["test"],
        "test_targets": pair_targets["test"],
        "test_baseline_categories": baseline_predictions["test"],
    }
    for name, result in results.items():
        probability_payload[
            f"{name}_validation_probabilities"
        ] = result["validation_probabilities"]
        probability_payload[
            f"{name}_test_probabilities"
        ] = result["test_probabilities"]
    np.savez_compressed(
        out_dir / "specialist_probabilities.npz",
        **probability_payload,
    )

    serializable_results = {}
    for name, result in results.items():
        serializable_results[name] = {
            key: value
            for key, value in result.items()
            if key
            not in {
                "validation_probabilities",
                "test_probabilities",
            }
        }
    summary = {
        "experiment": "class_1_vs_3_specialist",
        "source_dims": source_dims,
        "pair_samples": {
            split_name: int(len(indices))
            for split_name, indices in pair_indices.items()
        },
        "baseline": baseline_metrics,
        "specialists": serializable_results,
        "best_override_on_validation": best,
        "best_asymmetric_override_on_validation": best_asymmetric,
        "outputs": {
            "threshold_search": str(
                (out_dir / "threshold_search.csv").resolve()
            ),
            "asymmetric_threshold_search": str(
                (out_dir / "asymmetric_threshold_search.csv").resolve()
            ),
            "specialist_probabilities": str(
                (out_dir / "specialist_probabilities.npz").resolve()
            ),
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
