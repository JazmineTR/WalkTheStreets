import argparse
import json
from collections import Counter

import numpy as np

from .evaluate import load_records, normalize_record


def analyze_predictions(records):
    records = [
        normalize_record(record)
        for record in records
    ]

    obstacles = [
        obj
        for record in records
        for obj in record.get("obstacles", [])
    ]

    latencies = [
        record["latency_ms"]
        for record in records
        if record.get("latency_ms") is not None
    ]

    model_latency = {}

    for model in ["yolo", "seg", "depth"]:
        values = [
            record.get("model_ms", {}).get(model)
            for record in records
        ]

        values = [
            value for value in values
            if value is not None
        ]

        model_latency[model] = {
            "n_samples": len(values),
            "mean_ms": float(np.mean(values)) if values else None,
            "median_ms": float(np.median(values)) if values else None,
            "p95_ms": (
                float(np.percentile(values, 95))
                if values else None
            ),
            "max_ms": float(np.max(values)) if values else None,
        }

    return {
        "n_frames": len(records),
        "frames_with_detections": sum(
            bool(record.get("obstacles"))
            for record in records
        ),
        "total_detections": len(obstacles),
        "detections_by_class": dict(
            Counter(obj["class"] for obj in obstacles)
        ),
        "cue_distribution": dict(
            Counter(
                record["cue"]
                for record in records
                if record.get("cue") is not None
            )
        ),
        "segmentation_frames": sum(
            record.get("mask") is not None
            for record in records
        ),
        "depth_frames": sum(
            record.get("depth_m") is not None
            for record in records
        ),
        "mean_latency_ms": (
            float(np.mean(latencies))
            if latencies else None
        ),
        "p95_latency_ms": (
            float(np.percentile(latencies, 95))
            if latencies else None
        ),
        "model_latency": model_latency,
    }

    # reproduce the application's per-column walkability calculation
def compute_walkability(record):
    if record.get("mask") is None:
        return None

    grid = record["grid_size"]

    mask = np.asarray(record["mask"]).reshape(
        grid, grid
    )

    columns = {
        "left": [],
        "center": [],
        "right": [],
    }

    # match the lower-half region used in scene.ts
    for gy in range(grid // 2, grid):
        for gx in range(grid):
            x = (gx + 0.5) / grid

            if x < 1 / 3:
                col = "left"
            elif x < 2 / 3:
                col = "center"
            else:
                col = "right"

            columns[col].append(mask[gy, gx])

    return {
        col: float(np.mean(values))
        for col, values in columns.items()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()

    records = load_records(args.predictions)

    for record in records:
        walk = compute_walkability(record)

        if walk is None:
            continue

        print(
            f"Frame {record['frame_id']} | "
            f"left={walk['left']:.2f} | "
            f"center={walk['center']:.2f} | "
            f"right={walk['right']:.2f} | "
            f"cue={record['cue']}"
        )

    summary = analyze_predictions(records)

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()