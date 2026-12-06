import json
from pathlib import Path
import numpy as np

from PIL import Image, ImageDraw

ANNOTATION_DIR = Path("annotations/campus_tester")


def create_mask(annotation_path):
    with annotation_path.open("r") as file:
        annotation = json.load(file)

    width = annotation["imageWidth"]
    height = annotation["imageHeight"]

    # Initialize the entire image as non-walkable
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    # Fill each manually annotated walkable polygon
    for shape in annotation["shapes"]:
        if shape["label"] != "walkable":
            continue

        if shape["shape_type"] != "polygon":
            raise ValueError(
                f"Unsupported shape in {annotation_path}"
            )

        points = [
            tuple(point) for point in shape["points"]
        ]

        draw.polygon(points, fill=255)

    # Save the binary ground-truth mask
    output_path = annotation_path.with_name(
        f"{annotation_path.stem}_mask.png"
    )

    mask.save(output_path)
    print(f"Saved {output_path}")

def prepare_ground_truth():
    records = []
    grid_size = 32

    for path in sorted(ANNOTATION_DIR.glob("*_mask.png")):
        mask = np.asarray(Image.open(path).convert("L"))
        height, width = mask.shape

        # Sample the center of each grid cell
        ys = ((np.arange(grid_size) + 0.5)
              * height / grid_size).astype(int)

        xs = ((np.arange(grid_size) + 0.5)
              * width / grid_size).astype(int)

        # Convert the mask to a binary 32x32 grid
        grid = (mask[np.ix_(ys, xs)] > 0).astype(int)

        records.append({
            "sequence_id": "campus_tester",
            "frame_id": path.stem.replace("_mask", ""),
            "grid_size": grid_size,
            "mask": grid.flatten().tolist(),
            "depth_m": None,
            "obstacles": None,
            "cue": None,
            "safe_cues": None
        })

    output_path = Path(
        "data/evaluation/ground_truth/campus_tester.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(records, file, indent=2)

    print(f"Saved {len(records)} ground-truth records")
    print(f"Output: {output_path}")

def main():
    annotations = sorted(ANNOTATION_DIR.glob("*.json"))

    if not annotations:
        raise FileNotFoundError("No annotations found")

    for annotation_path in annotations:
        create_mask(annotation_path)

    prepare_ground_truth()
    
    print(f"\nCreated {len(annotations)} masks")


if __name__ == "__main__":
    main()