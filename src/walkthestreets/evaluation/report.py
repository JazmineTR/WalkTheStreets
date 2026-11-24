import json
import argparse
from pathlib import Path

def percentage(value):
    return f"{value * 100:.2f}%" if value is not None else "N/A"

def decimal(value, unit=""):
    if value is None:
        return "N/A"
    return f"{value:.3f}{unit}"

def generate_report(results_dir):
    results_dir = Path(results_dir)

    with open(results_dir / "evaluation_summary.json") as file:
        summary = json.load(file)

    seg = summary["segmentation"]
    depth = summary["depth"]
    detection = summary["detection"]
    guidance = summary["guidance"]
    performance = summary["performance"]

    report = f"""
# WalkTheStreets Evaluation Report

Number of evaluated frames: {summary['n_frames']}

## Walkable Region Segmentation

| Metric | Result |
|---|---|
| Dataset IoU | {percentage(seg['dataset_iou'])} |
| Mean Frame IoU | {percentage(seg['mean_frame_iou'])} |
| Pixel Accuracy | {percentage(seg['pixel_accuracy'])} |
| False Walkable Pixels | {seg['false_walkable_pixels']} |

## Depth Estimation

| Metric | Result |
|---|---|
| MAE | {decimal(depth['mae'], ' m')} |
| RMSE | {decimal(depth['rmse'], ' m')} |
| Absolute Relative Error | {percentage(depth['abs_rel'])} |
| Bias | {decimal(depth['bias'], ' m')} |
| Valid Coverage | {percentage(depth['valid_coverage'])} |

## Obstacle Detection

| Metric | Result |
|---|---|
| Correct Detections | {detection['tp']} |
| False Alarms | {detection['fp']} |
| Missed Obstacles | {detection['fn']} |
| Precision | {percentage(detection['precision'])} |
| Recall | {percentage(detection['recall'])} |
| F1 Score | {percentage(detection['f1'])} |
| mAP@50 | {percentage(detection['map_50'])} |
| mAP@50:95 | {percentage(detection['map_50_95'])} |

## Navigation Guidance

| Metric | Result |
|---|---|
| Cue Accuracy | {percentage(guidance['accuracy'])} |
| Missed Warnings | {guidance['missed_warnings']} |
| Missed Warning Rate | {percentage(guidance['missed_warning_rate'])} |
| Unnecessary Warnings | {guidance['unnecessary_warnings']} |
| Unsafe Guidance Rate | {percentage(guidance['unsafe_guidance_rate'])} |

## Mobile Performance

| Metric | Result |
|---|---|
| Mean Latency | {decimal(performance['mean_latency_ms'], ' ms')} |
| P95 Latency | {decimal(performance['p95_latency_ms'], ' ms')} |

## Figures

![Obstacle Performance](figures/obstacle_performance.png)

![Environmental Conditions](figures/condition_performance.png)

![Guidance Confusion Matrix](figures/guidance_confusion_matrix.png)

![Depth Errors](figures/depth_errors.png)

![Segmentation Performance](figures/segmentation_conditions.png)
"""

    output = results_dir / "report.md"
    output.write_text(report.strip(), encoding="utf-8")

    print(f"Evaluation report saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        default="results/mock"
    )

    args = parser.parse_args()
    generate_report(args.results)

if __name__ == "__main__":
    main()