import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .segmentation_metrics import (
    compute_segmentation_metrics,
)

from .depth_metrics import compute_depth_metrics

from .detection_metrics import (
    compute_detection_metrics,
    compute_map,
    summarize_counts,
)

from .guidance_metrics import compute_guidance_metrics

# load prediction or ground-truth records
def load_json(path):
    with open(path, "r") as file:
        return json.load(file)


def frame_key(record):
    return (
        record["sequence_id"],
        record["frame_id"]
    )

# index records and reject duplicate frame IDs
def index_frames(records):
    indexed = {}
    for record in records:
        key = frame_key(record)
        if key in indexed:
            raise ValueError(f"Duplicate frame: {key}")
        indexed[key] = record
    return indexed

# aggregate counts before calculating precision/recall
def aggregate_detections(dataframe):
    return summarize_counts(
        dataframe["tp"].sum(),
        dataframe["fp"].sum(),
        dataframe["fn"].sum()
    )

# run the complete evaluation pipeline
def evaluate(predictions, ground_truth, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_index = index_frames(predictions)
    truth_index = index_frames(ground_truth)

    if not truth_index:
        raise ValueError("Ground truth cannot be empty")

    missing = truth_index.keys() - prediction_index.keys()
    extra = prediction_index.keys() - truth_index.keys()

    # to not silently ignore frames that failed to process
    if missing or extra:
        raise ValueError(
            f"Frame mismatch: {len(missing)} missing "
            f"predictions, {len(extra)} extra predictions"
        )

    frame_results = []
    obstacle_results = []
    detection_frames = []

    all_predicted_cues = []
    all_actual_cues = []
    all_safe_cues = []

    all_predicted_depth = []
    all_actual_depth = []

    for key, actual in truth_index.items():
        predicted = prediction_index[key]
        # segmentation
        segmentation = compute_segmentation_metrics(
            predicted["mask"],
            actual["mask"]
        )
        # depth
        depth = compute_depth_metrics(
            predicted["depth_m"],
            actual["depth_m"]
        )
        all_predicted_depth.extend(
            np.asarray(predicted["depth_m"]).ravel()
        )
        all_actual_depth.extend(
            np.asarray(actual["depth_m"]).ravel()
        )
        # obstacle detection
        detection = compute_detection_metrics(
            predicted["obstacles"],
            actual["obstacles"]
        )
        detection_frames.append({
            "predictions": predicted["obstacles"],
            "ground_truth": actual["obstacles"],
        })
        # guidance
        all_predicted_cues.append(predicted["cue"])
        all_actual_cues.append(actual["cue"])
        all_safe_cues.append(actual.get("safe_cues"))
        frame_results.append({
            "sequence_id": key[0],
            "frame_id": key[1],
            "condition": actual["condition"],
            "iou": segmentation["iou"],
            "pixel_accuracy": segmentation["accuracy"],
            "seg_tp": segmentation["tp"],
            "seg_fp": segmentation["fp"],
            "seg_fn": segmentation["fn"],
            "seg_tn": segmentation["tn"],
            "depth_mae": depth["mae"],
            "depth_rmse": depth["rmse"],
            "depth_abs_rel": depth["abs_rel"],
            "depth_coverage": depth["valid_coverage"],
            "tp": detection["tp"],
            "fp": detection["fp"],
            "fn": detection["fn"],
            "predicted_cue": predicted["cue"],
            "actual_cue": actual["cue"],
            "correct_cue": int(
                predicted["cue"] == actual["cue"]
            ),
            "latency_ms": predicted.get("latency_ms"),
        })
        # evaluate each obstacle class independently
        classes = {
            obj["class"]
            for obj in (
                predicted["obstacles"]
                + actual["obstacles"]
            )
        }
        for label in sorted(classes):
            predicted_objects = [
                obj for obj in predicted["obstacles"]
                if obj["class"] == label
            ]
            actual_objects = [
                obj for obj in actual["obstacles"]
                if obj["class"] == label
            ]
            metrics = compute_detection_metrics(
                predicted_objects,
                actual_objects
            )
            obstacle_results.append({
                "class": label,
                "condition": actual["condition"],
                **metrics,
            })
    frames_df = pd.DataFrame(frame_results)
    obstacles_df = pd.DataFrame(
        obstacle_results,
        columns=[
            "class", "condition",
            "tp", "fp", "fn",
            "precision", "recall", "f1"
        ]
    )
    frames_df.to_csv(
        output_dir / "frame_metrics.csv",
        index=False
    )
    # aggregate by obstacle type
    obstacle_summary = []
    for label, group in obstacles_df.groupby("class"):

        obstacle_summary.append({
            "class": label,
            **aggregate_detections(group),
        })
    pd.DataFrame(
        obstacle_summary,
        columns=[
            "class", "tp", "fp", "fn",
            "precision", "recall", "f1"
        ]
    ).to_csv(
        output_dir / "obstacle_metrics.csv",
        index=False
    )
    # aggregate by environmental condition
    condition_summary = []
    for condition, group in frames_df.groupby("condition"):
        condition_summary.append({
            "condition": condition,
            "n_frames": len(group),
            **aggregate_detections(group),
            "mean_iou": group["iou"].mean(),
            "mean_frame_depth_mae": group["depth_mae"].mean(),
            "guidance_accuracy": group["correct_cue"].mean(),
        })
    pd.DataFrame(condition_summary).to_csv(
        output_dir / "condition_metrics.csv",
        index=False
    )
    # overall guidance evaluation
    guidance = compute_guidance_metrics(
        all_predicted_cues,
        all_actual_cues,
        safe_cues=all_safe_cues
    )
    # overall depth evaluation
    depth_summary = compute_depth_metrics(
        all_predicted_depth,
        all_actual_depth
    )
    # dataset-level segmentation IoU
    seg_tp = int(frames_df["seg_tp"].sum())
    seg_fp = int(frames_df["seg_fp"].sum())
    seg_fn = int(frames_df["seg_fn"].sum())

    union = seg_tp + seg_fp + seg_fn
    dataset_iou = seg_tp / union if union else 1.0

    # aataset-level mAP
    map_results = compute_map(detection_frames)
    map_thresholds = np.linspace(0.5, 0.95, 10)
    map_values = [
        compute_map(detection_frames, threshold)["map"]
        for threshold in map_thresholds
    ]
    valid_ap = [
        value for value in map_values
        if value is not None
    ]
    latency = frames_df["latency_ms"].dropna()
    summary = {
        "n_frames": len(frames_df),
        "segmentation": {
            "dataset_iou": dataset_iou,
            "mean_frame_iou": float(
                frames_df["iou"].mean()
            ),
            "pixel_accuracy": float(
                frames_df["pixel_accuracy"].mean()
            ),
            "false_walkable_pixels": seg_fp,
        },
        "depth": depth_summary,
        "detection": {
            **aggregate_detections(frames_df),
            "map_50": map_results["map"],
            "map_50_95": (
                float(np.mean(valid_ap))
                if valid_ap else None
            ),
            "ap_by_class": map_results["ap_by_class"],
        },
        "guidance": guidance,
        "performance": {
            "mean_latency_ms": (
                float(latency.mean())
                if len(latency) else None
            ),
            "p95_latency_ms": (
                float(latency.quantile(0.95))
                if len(latency) else None
            ),
        },
    }

    with open(
        output_dir / "evaluation_summary.json", "w"
    ) as file:
        json.dump(summary, file, indent=4, allow_nan=False)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate WalkTheStreets predictions"
    )

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", default="results")

    args = parser.parse_args()

    predictions = load_json(args.predictions)
    ground_truth = load_json(args.ground_truth)

    summary = evaluate(
        predictions,
        ground_truth,
        args.output
    )

    print(json.dumps(summary, indent=4))
    print(f"\nResults saved to {args.output}/")

if __name__ == "__main__":
    main()