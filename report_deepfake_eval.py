#!/usr/bin/env python3
"""Accuracy report for Deepfake-Eval-2024 dataset using ground truth labels.

Unlike report.py (which infers ground truth from base vs generated images),
this script uses the Ground Truth label from the dataset's CSV metadata
stored in images.extra->'csv_metadata'->'Ground Truth'.
"""

import argparse
import sqlite3
from collections import defaultdict

import config

DB_PATH = f"{config.DATA_DIR}/images.db"
THRESHOLD = 0.5


def get_data(group: int = 4):
    """Fetch detection scores with ground truth labels for deepfake_eval images.

    Returns list of dicts: [{image_id, label, detector, ai_score}, ...]
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """
        SELECT
            i.id as image_id,
            json_extract(i.extra, '$.csv_metadata.Ground Truth') as label,
            d.detector,
            d.ai_score
        FROM detection_results d
        JOIN images i ON d.image_ref_id = i.image_ref_id
        WHERE i."group" = ? AND i.category = 'deepfake_eval'
        """,
        (group,),
    ).fetchall()

    conn.close()
    return [dict(r) for r in rows]


def print_accuracy_report(group: int = 4, threshold: float = THRESHOLD):
    """Print per-detector accuracy and ensemble max-score accuracy."""
    data = get_data(group=group)
    if not data:
        print("No detection results found for deepfake_eval images.")
        return

    # Organize: detector -> [{image_id, label, ai_score}]
    by_detector = defaultdict(list)
    for row in data:
        by_detector[row["detector"]].append(row)

    # Also organize by image for max-score ensemble
    # image_id -> {label, scores: {detector: ai_score}}
    by_image = defaultdict(lambda: {"label": None, "scores": {}})
    for row in data:
        by_image[row["image_id"]]["label"] = row["label"]
        by_image[row["image_id"]]["scores"][row["detector"]] = row["ai_score"]

    detectors = sorted(by_detector.keys())

    # --- Per-detector accuracy ---
    det_width = 16
    print(f"\n{'=' * 100}")
    print(f"DEEPFAKE-EVAL ACCURACY REPORT (threshold={threshold})")
    print(f"{'=' * 100}")

    header = (
        f"{'Detector':<{det_width}} | {'Accuracy':>7} "
        f"| {'Fake→Fake':>14} "
        f"| {'Real→Real':>14} "
        f"| {'Total':>6} | {'Fake':>6} | {'Real':>6} | {'N/A':>4}"
    )
    print(header)
    print("-" * len(header))

    detector_accuracies = {}

    for det in detectors:
        entries = by_detector[det]
        correct = 0
        total_labeled = 0
        tp = 0  # Fake correctly detected as AI
        tn = 0  # Real correctly not detected
        fake_count = 0
        real_count = 0
        no_label = 0

        for e in entries:
            label = (e["label"] or "").strip()
            if not label:
                no_label += 1
                continue

            total_labeled += 1
            predicted_fake = e["ai_score"] >= threshold

            if label == "Fake":
                fake_count += 1
                if predicted_fake:
                    tp += 1
                    correct += 1
            elif label == "Real":
                real_count += 1
                if not predicted_fake:
                    tn += 1
                    correct += 1

        acc = correct / total_labeled if total_labeled > 0 else 0
        tpr = tp / fake_count if fake_count > 0 else 0  # sensitivity
        tnr = tn / real_count if real_count > 0 else 0  # specificity

        detector_accuracies[det] = acc

        fake_cell = f"{tp}/{fake_count} ({tpr:.0%})"
        real_cell = f"{tn}/{real_count} ({tnr:.0%})"
        row = (
            f"{det:<{det_width}} | {acc:>8.1%} "
            f"| {fake_cell:>14} "
            f"| {real_cell:>14} "
            f"| {total_labeled:>6} | {fake_count:>6} | {real_count:>6} | {no_label:>4}"
        )
        print(row)

    # Average across detectors
    print("-" * len(header))
    if detector_accuracies:
        avg_acc = sum(detector_accuracies.values()) / len(detector_accuracies)
        print(f"{'AVG (detectors)':<{det_width}} | {avg_acc:>8.1%} |")

    # --- Ensemble methods ---
    def print_ensemble(name, agg_func, by_image, threshold):
        print(f"\n{'=' * 100}")
        print(f"{name} (threshold={threshold})")
        print(f"{'=' * 100}")

        correct = 0
        total_labeled = 0
        tp = tn = fake_count = real_count = 0

        for image_id, info in by_image.items():
            label = (info["label"] or "").strip()
            if not label:
                continue
            scores = info["scores"]
            if not scores:
                continue

            score = agg_func(scores.values())
            predicted_fake = score >= threshold
            total_labeled += 1

            if label == "Fake":
                fake_count += 1
                if predicted_fake:
                    tp += 1
                    correct += 1
            elif label == "Real":
                real_count += 1
                if not predicted_fake:
                    tn += 1
                    correct += 1

        acc = correct / total_labeled if total_labeled > 0 else 0
        tpr = tp / fake_count if fake_count > 0 else 0
        tnr = tn / real_count if real_count > 0 else 0
        fp = real_count - tn
        fn = fake_count - tp
        fpr = fp / real_count if real_count > 0 else 0
        fnr = fn / fake_count if fake_count > 0 else 0

        print(f"  Accuracy:       {acc:>7.1%}  ({correct}/{total_labeled})")
        print(f"  True positive:  {tpr:>7.1%}  ({tp}/{fake_count})   Fake correctly flagged")
        print(f"  True negative:  {tnr:>7.1%}  ({tn}/{real_count})   Real correctly passed")
        print(f"  False positive: {fpr:>7.1%}  ({fp}/{real_count})   Real incorrectly flagged")
        print(f"  False negative: {fnr:>7.1%}  ({fn}/{fake_count})   Fake incorrectly passed")

    def avg_score(values):
        vals = list(values)
        return sum(vals) / len(vals)

    print_ensemble("MAX-SCORE ENSEMBLE", max, by_image, threshold)
    print_ensemble("AVG-SCORE ENSEMBLE", avg_score, by_image, threshold)
    print_ensemble("MIN-SCORE ENSEMBLE", min, by_image, threshold)

    print(f"\n* Threshold: {threshold}")


def main():
    parser = argparse.ArgumentParser(
        description="Accuracy report for Deepfake-Eval-2024 using ground truth labels"
    )
    parser.add_argument(
        "--group", "-g", type=int, default=4, help="Image group (default: 4)"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=THRESHOLD, help="Detection threshold"
    )
    args = parser.parse_args()

    print_accuracy_report(group=args.group, threshold=args.threshold)


if __name__ == "__main__":
    main()
