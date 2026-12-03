import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from .evaluate import load_records

def visualize_predictions(records, image_dir, output_dir):
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        sequence = record["sequence_id"]
        frame = record["frame_id"]

        image_path = image_dir / sequence / f"{frame}.jpg"

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        image = plt.imread(image_path)
        height, width = image.shape[:2]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # original image
        axes[0].imshow(image)
        axes[0].set_title("Original image")

        # predicted walkability mask
        if record.get("mask") is not None:
            grid = record["grid_size"]

            mask = np.asarray(record["mask"]).reshape(
                grid, grid
            )

            axes[1].imshow(
                mask,
                cmap="gray",
                vmin=0,
                vmax=1,
                interpolation="nearest"
            )

            # actual guidance regions
            axes[1].axvline(
                grid / 3 - 0.5,
                linestyle="--"
            )

            axes[1].axvline(
                2 * grid / 3 - 0.5,
                linestyle="--"
            )

            # only the lower half is used for guidance
            axes[1].axhline(
                grid / 2 - 0.5,
                linestyle="--"
            )

        axes[1].set_title("Predicted walkability")

        # predicted obstacle detections
        axes[2].imshow(image)

        for obj in record.get("obstacles", []):
            x1, y1, x2, y2 = obj["box"]

            x1 *= width
            x2 *= width
            y1 *= height
            y2 *= height

            rectangle = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )

            axes[2].add_patch(rectangle)

            axes[2].text(
                x1,
                y1,
                f"{obj['class']} {obj['score']:.2f}",
                color="white",
                fontsize=9,
                bbox={"facecolor": "red", "alpha": 0.7}
            )

        axes[2].set_title("YOLO detections")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{sequence}/{frame} | "
            f"Cue: {record['cue']} | "
            f"Latency: {record['latency_ms']} ms"
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{sequence}_{frame}.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

    print(f"Visualizations saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    records = load_records(args.predictions)

    visualize_predictions(
        records,
        args.images,
        args.output
    )


if __name__ == "__main__":
    main()