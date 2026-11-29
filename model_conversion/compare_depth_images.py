
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.lite.python.interpreter import Interpreter
from transformers import AutoImageProcessor

from convert_depth import MODEL_ID

BASE_DIR = Path(__file__).parent

IMAGE_PATH = BASE_DIR / "test_images" / "sidewalk.jpg"


def predict_depth(model_path, image, input_size, processor):

    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=4
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Preprocess image using original model settings
    inputs = processor(
        images=image,
        size={
            "height": input_size,
            "width": input_size
        },
        keep_aspect_ratio=False,
        return_tensors="np"
    )

    input_data = inputs["pixel_values"]

    # Convert NCHW to NHWC
    if tuple(input_details["shape"]) == (
        1, input_size, input_size, 3
    ):
        input_data = input_data.transpose(0, 2, 3, 1)

    input_data = input_data.astype(
        input_details["dtype"]
    )

    interpreter.set_tensor(
        input_details["index"],
        input_data
    )

    # Warmup
    interpreter.invoke()

    latencies = []

    for i in range(5):

        start = time.perf_counter()

        interpreter.invoke()

        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    depth = interpreter.get_tensor(
        output_details["index"]
    )

    depth = np.squeeze(depth)

    # Resize depth map to original image dimensions
    depth_image = Image.fromarray(
        depth.astype(np.float32)
    )

    depth_resized = np.array(
        depth_image.resize(
            image.size,
            Image.Resampling.BILINEAR
        )
    )

    latency = np.mean(latencies)

    print(f"\nResolution: {input_size}x{input_size}")
    print(f"Latency: {latency:.2f} ms")
    print(f"FPS: {1000 / latency:.3f}")
    print(f"Minimum depth: {depth.min():.2f} m")
    print(f"Maximum depth: {depth.max():.2f} m")
    print(f"Mean depth: {depth.mean():.2f} m")

    return depth_resized, latency


def main():

    image = Image.open(IMAGE_PATH).convert("RGB")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID
    )

    depth_518, latency_518 = predict_depth(
        BASE_DIR / "depth_tflite" /
        "depth_anything_float32.tflite",
        image,
        518,
        processor
    )

    depth_280, latency_280 = predict_depth(
        BASE_DIR / "depth_tflite_280" /
        "depth_anything_280_float32.tflite",
        image,
        280,
        processor
    )

    # Compare depth predictions
    difference = np.abs(depth_518 - depth_280)

    mae = np.mean(difference)

    rmse = np.sqrt(
        np.mean(difference ** 2)
    )

    print("\n========== RESOLUTION COMPARISON ==========")
    print(f"Mean absolute difference: {mae:.4f} m")
    print(f"RMSE: {rmse:.4f} m")
    print(f"Maximum difference: {difference.max():.4f} m")
    print(f"Speed improvement: {latency_518 / latency_280:.2f}x")

    # Shared color scale for fair comparison
    vmin = min(depth_518.min(), depth_280.min())
    vmax = max(depth_518.max(), depth_280.max())

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        depth_518,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )

    axes[1].set_title(
        f"518x518\n{latency_518:.1f} ms"
    )

    depth_plot = axes[2].imshow(
        depth_280,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )

    axes[2].set_title(
        f"280x280\n{latency_280:.1f} ms"
    )

    difference_plot = axes[3].imshow(
        difference,
        cmap="hot"
    )

    axes[3].set_title(
        f"Absolute Difference\nMAE: {mae:.3f} m"
    )

    for ax in axes:
        ax.axis("off")

    fig.colorbar(
        depth_plot,
        ax=[axes[1], axes[2]],
        label="Predicted depth (m)",
        shrink=0.6
    )

    fig.colorbar(
        difference_plot,
        ax=axes[3],
        label="Depth difference (m)",
        shrink=0.6
    )

    output_path = BASE_DIR / "depth_comparison.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nComparison saved to:", output_path)

    plt.show()


if __name__ == "__main__":
    main()
