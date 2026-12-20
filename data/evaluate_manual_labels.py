"""Evaluate newly entered manual labels against frozen held-out predictions.

This script does not run the detector again or modify any labels.
Run from the project root: python data/evaluate_manual_labels.py
"""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "outputs" / "held_out_test_predictions.csv"
ANNOTATIONS = ROOT / "data" / "annotations" / "ground_truth.csv"
OUTCOMES = ("Potential Offside", "Onside", "Uncertain")
BALL_TOLERANCE = 15  # pixels at 720-pixel image height


def evaluate_manual_labels(predictions, labels):
    ground_truth = {row["image_id"]: row for row in labels if row["split"] == "test"}
    confusion = np.zeros((3, 3), dtype=int)
    errors = []
    ball_total = 0
    for record in predictions:
        label = ground_truth.get(record["image_id"])
        if label is None:
            continue
        expected = label["expected_result"]
        if expected in OUTCOMES:
            confusion[OUTCOMES.index(expected), OUTCOMES.index(record["status"])] += 1
        if label["ball_x"].strip() and label["ball_y"].strip():
            ball_total += 1
            if str(record["ball_x"]).strip() and str(record["ball_y"]).strip():
                dx = float(record["ball_x"]) - float(label["ball_x"])
                dy = float(record["ball_y"]) - float(label["ball_y"])
                errors.append(float(np.hypot(dx, dy) * 720 / float(record["height"])))

    total = int(confusion.sum())
    return {
        "manual_offside_labels": total,
        "offside_accuracy": float(np.trace(confusion) / total) if total else None,
        "offside_coverage_on_labelled_images": float(confusion[:, :2].sum() / total) if total else None,
        "offside_confusion_matrix": confusion.tolist() if total else None,
        "offside_matrix_labels": list(OUTCOMES),
        "manual_ball_labels": ball_total,
        "selected_labelled_balls": len(errors),
        "ball_selection_coverage": len(errors) / ball_total if ball_total else None,
        "ball_within_15px_of_label": sum(error <= BALL_TOLERANCE for error in errors),
        "ball_localization_recall_at_15px": sum(error <= BALL_TOLERANCE for error in errors) / ball_total if ball_total else None,
        "median_ball_error_720px": float(np.median(errors)) if errors else None,
    }


if __name__ == "__main__":
    if not PREDICTIONS.is_file():
        raise SystemExit("Run the final held-out evaluation notebook cell first to save the predictions CSV.")
    with PREDICTIONS.open(encoding="utf-8", newline="") as file:
        predictions = list(csv.DictReader(file))
    with ANNOTATIONS.open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))
    print(json.dumps(evaluate_manual_labels(predictions, labels), indent=2))
