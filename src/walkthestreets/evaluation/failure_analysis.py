import argparse
from pathlib import Path

import pandas as pd

def analyze_failures(results_dir):
    results_dir = Path(results_dir)
    frames = pd.read_csv(results_dir / "frame_metrics.csv")
    failures_dir = results_dir / "failures"
    failures_dir.mkdir(exist_ok=True)

    # frames containing missed obstacles
    missed = frames[frames["fn"] > 0]
    # frames containing false obstacle detections
    false_alarms = frames[frames["fp"] > 0]
    # ground-truth warnings incorrectly labeled clear
    missed_warnings = frames[
        frames["actual_cue"].isin([
            "veer_left",
            "veer_right",
            "stop"
        ])
        & (frames["predicted_cue"] == "clear_ahead")
    ]
    # poor segmentation based on example threshold
    poor_segmentation = frames[
        frames["iou"] < 0.5
    ]
    # large mean depth error based on example threshold
    poor_depth = frames[
        frames["depth_mae"] > 0.5
    ]
    # all incorrect guidance predictions
    incorrect_guidance = frames[
        frames["correct_cue"] == 0
    ]
    categories = {
        "missed_obstacles": missed,
        "false_alarms": false_alarms,
        "missed_warnings": missed_warnings,
        "poor_segmentation": poor_segmentation,
        "poor_depth": poor_depth,
        "incorrect_guidance": incorrect_guidance,
    }

    for name, dataframe in categories.items():
        dataframe.to_csv(
            failures_dir / f"{name}.csv",
            index=False
        )
        print(f"{name}: {len(dataframe)} frames")

    print(f"\nFailure analysis saved to {failures_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/mock")
    args = parser.parse_args()
    analyze_failures(args.results)

if __name__ == "__main__":
    main()