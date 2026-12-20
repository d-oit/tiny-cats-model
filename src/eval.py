"""Evaluate a cats classifier against a validation or held-out split."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import torch

from dataset import cats_eval_loader
from model import load_checkpoint_with_metadata
from model_contract import (
    CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_LABELS,
    classifier_labels,
    validate_classifier_metadata,
)
from safe_checkpoint import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cats classifier")
    parser.add_argument("--data-dir", default="data/cats", help="Dataset root")
    parser.add_argument("--checkpoint", default="cats_model.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--split-manifest", default=None)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--absolute-paths", action="store_true")
    parser.add_argument(
        "--report", default="artifacts/evaluation/evaluation_report.json"
    )
    parser.add_argument("--max-failures", type=int, default=0)
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        default=None,
        help=(
            "Compare two saved classifier reports instead of evaluating; "
            "refuses pairs from different datasets, splits or label orders"
        ),
    )
    return parser.parse_args()


def _confusion_stats(
    y_true: list[int], y_pred: list[int], n_classes: int
) -> list[list[int]]:
    """Return an n_classes x n_classes confusion matrix (rows=true, cols=pred)."""
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
    return matrix


def _per_class_prf(
    matrix: list[list[int]],
) -> tuple[list[float], list[float], list[float]]:
    """Calculate per-class precision, recall and F1 from a confusion matrix."""
    n = len(matrix)
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for c in range(n):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(n)) - tp
        fn = sum(matrix[c][k] for k in range(n)) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return precisions, recalls, f1s


def _aggregate_f1(f1s: list[float], support: list[int]) -> tuple[float, float]:
    """Return macro and support-weighted F1, deriving total from support."""
    if len(f1s) != len(support):
        raise ValueError(
            f"f1s and support lengths differ ({len(f1s)} != {len(support)})"
        )
    total = sum(support)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    weighted_f1 = sum(f * s for f, s in zip(f1s, support)) / total if total else 0.0
    return macro_f1, weighted_f1


def _roc_auc(y_true: list[int], scores: list[float]) -> float | None:
    """Binary ROC-AUC via the Mann-Whitney rank statistic (exact, tie-safe).

    Returns None when only one class is present (AUC is undefined).
    """
    pos = [score for truth, score in zip(y_true, scores) if truth == 1]
    neg = [score for truth, score in zip(y_true, scores) if truth == 0]
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    rank_sum = sum(ranks[idx] for idx, truth in enumerate(y_true) if truth == 1)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _average_precision(y_true: list[int], scores: list[float]) -> float | None:
    """Binary average precision (step-wise PR-AUC over sorted thresholds).

    AP = sum of precision at each threshold times the recall gained there,
    over the unique scores in descending order. Tied scores are one
    threshold: their positives are counted together, so the result never
    depends on the file order that produced the ties.
    Returns None when no positives are present (AP is undefined).
    """
    n_pos = sum(y_true)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ap = 0.0
    tp = 0
    fp = 0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        group_pos = sum(y_true[idx] for idx in order[i : j + 1])
        tp += group_pos
        fp += (j - i + 1) - group_pos
        precision = tp / (tp + fp)
        # Recall rises by group_pos / n_pos at this threshold.
        ap += precision * (group_pos / n_pos)
        i = j + 1
    return ap


def _threshold_sweep(
    y_true: list[int], scores: list[float]
) -> tuple[float, float, float]:
    """Return (best threshold, best macro F1, accuracy at best threshold).

    Sweeps every unique score as an operating threshold (predict positive when
    score >= threshold) and reports the F1-optimal operating point.
    """
    if not y_true:
        return 0.0, 0.0, 0.0
    thresholds = sorted(set(scores) | {0.5})
    best_threshold = 0.5
    best_f1 = -1.0
    best_accuracy = 0.0
    for threshold in thresholds:
        preds = [1 if score >= threshold else 0 for score in scores]
        tp = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 0)
        tn = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_pos = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        n = len(y_true)
        f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        macro_f1 = (f1_pos + f1_neg) / 2
        accuracy = (tp + tn) / n
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_threshold = threshold
            best_accuracy = accuracy
    return best_threshold, best_f1, best_accuracy


def evaluate(
    data_dir: str = "data/cats",
    checkpoint: str = "cats_model.pt",
    batch_size: int = 32,
    backbone: str | None = None,
    report: str = "evaluation_report.json",
    max_failures: int = 0,
    *,
    num_classes: int | None = None,
    split_manifest: str | None = None,
    test_dir: str | None = None,
    split: str = "val",
    absolute_paths: bool = False,
) -> dict:
    """Evaluate a checkpoint and write metrics plus split/checkpoint provenance."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model, metadata = load_checkpoint_with_metadata(checkpoint)
    validate_classifier_metadata(
        metadata,
        expected_backbone=backbone,
        expected_num_classes=num_classes,
    )
    labels = list(classifier_labels(metadata))
    architecture = metadata.get("architecture")
    input_metadata = metadata.get("input")
    if not isinstance(architecture, dict) or not isinstance(input_metadata, dict):
        raise ValueError("Checkpoint architecture and input metadata must be objects")
    num_classes_value = architecture.get("num_classes")
    backbone_value = architecture.get("name")
    input_shape = input_metadata.get("shape")
    if isinstance(num_classes_value, bool) or not isinstance(
        num_classes_value, (int, str)
    ):
        raise ValueError("Checkpoint num_classes must be an integer")
    if not isinstance(backbone_value, str):
        raise ValueError("Checkpoint backbone name must be a string")
    if (
        not isinstance(input_shape, list)
        or len(input_shape) < 3
        or not isinstance(input_shape[2], int)
    ):
        raise ValueError("Checkpoint input shape must contain integer image dimensions")
    metadata_classes = int(num_classes_value)
    model_backbone = backbone_value
    image_size = input_shape[2]
    if image_size != CLASSIFIER_IMAGE_SIZE:
        raise ValueError(f"Unsupported checkpoint image size: {image_size}")

    loader, samples, _dataset_classes, provenance = cats_eval_loader(
        data_dir,
        split=split,
        split_manifest=split_manifest,
        test_dir=test_dir,
        batch_size=batch_size,
        image_size=image_size,
    )
    if set(labels) != set(CLASSIFIER_LABELS):
        raise ValueError(
            f"Checkpoint labels must map to {CLASSIFIER_LABELS}, got {labels}"
        )
    label_remap = torch.tensor(
        [labels.index(label) for label in CLASSIFIER_LABELS],
        dtype=torch.long,
        device=device,
    )
    positive_index = labels.index(CLASSIFIER_LABELS[0])
    model = model.to(device)
    model.eval()
    all_labels: list[int] = []
    all_preds: list[int] = []
    pred_confidences: list[float] = []
    positive_scores: list[float] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            yb = label_remap[yb]
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            for pred, label, row in zip(preds, yb, probs):
                all_labels.append(label.item())
                all_preds.append(pred.item())
                pred_confidences.append(row[pred].item())
                positive_scores.append(row[positive_index].item())

    if len(labels) != metadata_classes or any(
        label < 0 or label >= metadata_classes for label in all_labels + all_preds
    ):
        raise ValueError("Dataset labels do not match checkpoint output labels")
    total = len(all_labels)
    correct = sum(int(p == t) for p, t in zip(all_preds, all_labels))
    accuracy = correct / total if total else 0.0
    per_class_correct = dict.fromkeys(labels, 0)
    per_class_total = dict.fromkeys(labels, 0)
    for pred, truth in zip(all_preds, all_labels):
        per_class_total[labels[truth]] += 1
        if pred == truth:
            per_class_correct[labels[truth]] += 1
    per_class = {
        name: per_class_correct[name] / max(per_class_total[name], 1) for name in labels
    }
    confusion_matrix = _confusion_stats(all_labels, all_preds, metadata_classes)
    precisions, recalls, f1s = _per_class_prf(confusion_matrix)
    support = [per_class_total[name] for name in labels]
    macro_f1, weighted_f1 = _aggregate_f1(f1s, support)
    binary_truth = [1 if label == positive_index else 0 for label in all_labels]
    roc_auc = _roc_auc(binary_truth, positive_scores)
    average_precision = _average_precision(binary_truth, positive_scores)
    best_threshold, best_f1, accuracy_at_best = _threshold_sweep(
        binary_truth, positive_scores
    )

    data_root = Path(test_dir) if test_dir is not None else Path(data_dir)
    paths: list[str] = []
    for sample_path, _ in samples:
        path = Path(sample_path)
        paths.append(
            str(path.resolve())
            if absolute_paths
            else path.relative_to(data_root).as_posix()
        )
    failure_cases = [
        {
            "image": paths[i],
            "true": labels[all_labels[i]],
            "predicted": labels[all_preds[i]],
            "confidence": pred_confidences[i],
        }
        for i in range(total)
        if all_preds[i] != all_labels[i]
    ]
    num_failures = len(failure_cases)
    failures = failure_cases[:max_failures] if max_failures > 0 else failure_cases
    model_hash = sha256_file(checkpoint)
    per_class_support = {name: per_class_total[name] for name in labels}

    print(f"Overall accuracy: {accuracy:.4f} ({correct}/{total})")
    for name in labels:
        print(f"  {name}: {per_class[name]:.4f} (support={per_class_total[name]})")
    if roc_auc is not None:
        print(f"  ROC-AUC: {roc_auc:.4f}")
    if average_precision is not None:
        print(f"  PR-AUC (average precision): {average_precision:.4f}")
    print(
        f"  Best F1 threshold on P({CLASSIFIER_LABELS[0]}): "
        f"{best_threshold:.4f} (macro F1={best_f1:.4f}, accuracy={accuracy_at_best:.4f})"
    )
    report_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint,
        "data_dir": data_dir,
        "device": str(device),
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "evaluated_samples": total,
        "class_names": labels,
        "labels": labels,
        "per_class_support": per_class_support,
        "dataset_hash": provenance["dataset_hash"],
        "split_hash": provenance["split_hash"],
        "model_sha256": model_hash,
        "split_source": provenance["source"],
        "backbone": model_backbone,
        "precision": {name: precisions[i] for i, name in enumerate(labels)},
        "recall": {name: recalls[i] for i, name in enumerate(labels)},
        "f1": {name: f1s[i] for i, name in enumerate(labels)},
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "best_f1_threshold": best_threshold,
        "best_f1": best_f1,
        "accuracy_at_best_f1_threshold": accuracy_at_best,
        "confusion_matrix": confusion_matrix,
        "num_failures": num_failures,
        "image_paths": paths,
        "failure_cases": failures,
    }
    report_path = Path(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_data, indent=2) + "\n")
    print(f"Report written to {report_path}")
    return {
        **report_data,
        "per_class": per_class,
        "failure_cases": failures,
    }


def compare_reports(baseline: str | Path, candidate: str | Path) -> dict[str, Any]:
    """Compare two saved classifier evaluation reports.

    The comparison is only meaningful when both reports describe the same
    held-out data and label order, so mismatched (or unverifiable) pairs are
    refused instead of producing a misleading delta.

    Returns:
        Dict with the normalized metric deltas and the shared provenance.

    Raises:
        ValueError: when the reports cannot be compared.
    """
    baseline_path = Path(baseline)
    candidate_path = Path(candidate)
    try:
        left = json.loads(baseline_path.read_text())
        right = json.loads(candidate_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read evaluation reports: {error}") from error
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Evaluation reports must be JSON objects")

    for field_name in ("dataset_hash", "split_hash"):
        left_value = left.get(field_name)
        right_value = right.get(field_name)
        if left_value is None or right_value is None:
            raise ValueError(
                f"Cannot compare: {field_name} is missing from one of the reports"
            )
        if left_value != right_value:
            raise ValueError(
                f"Cannot compare: {field_name} differs ({left_value} != {right_value})"
            )
    left_source = left.get("split_source")
    right_source = right.get("split_source")
    if left_source != right_source:
        raise ValueError(
            f"Cannot compare: split source differs ({left_source!r} != {right_source!r})"
        )
    left_labels = left.get("labels") or left.get("class_names")
    right_labels = right.get("labels") or right.get("class_names")
    if not left_labels or left_labels != right_labels:
        raise ValueError(
            f"Cannot compare: label order differs ({left_labels!r} != {right_labels!r})"
        )

    def delta(field_name: str) -> float | None:
        left_value = left.get(field_name)
        right_value = right.get(field_name)
        if left_value is None or right_value is None:
            return None
        return float(right_value) - float(left_value)

    metrics = ["accuracy", "macro_f1", "weighted_f1", "roc_auc", "average_precision"]
    comparison: dict[str, Any] = {
        "baseline": str(baseline_path),
        "candidate": str(candidate_path),
        "dataset_hash": left.get("dataset_hash"),
        "split_hash": left.get("split_hash"),
        "split_source": left_source,
        "labels": left_labels,
        "metrics": {
            name: {
                "baseline": left.get(name),
                "candidate": right.get(name),
                "delta": delta(name),
            }
            for name in metrics
        },
        "per_class_recall": {
            label: {
                "baseline": (left.get("recall") or {}).get(label),
                "candidate": (right.get("recall") or {}).get(label),
                "delta": (
                    float((right.get("recall") or {})[label])
                    - float((left.get("recall") or {})[label])
                    if label in (left.get("recall") or {})
                    and label in (right.get("recall") or {})
                    else None
                ),
            }
            for label in left_labels
        },
    }
    return comparison


def main() -> None:
    args = parse_args()
    if args.compare:
        try:
            comparison = compare_reports(*args.compare)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for name, values in comparison["metrics"].items():
            if values["delta"] is None:
                continue
            print(
                f"{name}: {values['baseline']:.4f} -> {values['candidate']:.4f} "
                f"({values['delta']:+.4f})"
            )
        return
    evaluate(
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        backbone=args.backbone,
        num_classes=args.num_classes,
        report=args.report,
        max_failures=args.max_failures,
        split_manifest=args.split_manifest,
        test_dir=args.test_dir,
        split=args.split,
        absolute_paths=args.absolute_paths,
    )


if __name__ == "__main__":
    main()
