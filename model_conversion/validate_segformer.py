
from pathlib import Path
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.lite.python.interpreter import Interpreter
from transformers import (
    AutoImageProcessor,
    AutoModelForSemanticSegmentation
)

from convert_segformer import (
    MODEL_ID,
    INPUT_SIZE,
    SegmentationModel
)

BASE_DIR = Path(__file__).parent

MODEL_PATH = (
    BASE_DIR / "segformer_tflite" /
    "segformer_float32.tflite"
)

IMAGE_PATH = BASE_DIR / "test_images" / "sidewalk.jpg"

SIDEWALK_ID = 1

# Cityscapes color palette
COLORS = np.array([
    [128, 64, 128],    # Road
    [244, 35, 232],    # Sidewalk
    [70, 70, 70],      # Building
    [102, 102, 156],   # Wall
    [190, 153, 153],   # Fence
    [153, 153, 153],   # Pole
    [250, 170, 30],    # Traffic light
    [220, 220, 0],     # Traffic sign
    [107, 142, 35],    # Vegetation
    [152, 251, 152],   # Terrain
    [70, 130, 180],    # Sky
    [220, 20, 60],     # Person
    [255, 0, 0],       # Rider
    [0, 0, 142],       # Car
    [0, 0, 70],        # Truck
    [0, 60, 100],      # Bus
    [0, 80, 100],      # Train
    [0, 0, 230],       # Motorcycle
    [119, 11, 32]      # Bicycle
], dtype=np.uint8)


def main():

    print("Loading original SegFormer model...")

    original_model = (
        AutoModelForSemanticSegmentation.from_pretrained(
            MODEL_ID
        )
    )

    labels = original_model.config.id2label

    model = SegmentationModel(original_model)
    model.eval()

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID
    )

    # Load real test image
    image = Image.open(IMAGE_PATH).convert("RGB")

    inputs = processor(
        images=image,
        size={
            "height": INPUT_SIZE,
            "width": INPUT_SIZE
        },
        return_tensors="pt"
    )

    input_tensor = inputs["pixel_values"]

    # Original PyTorch prediction
    print("Running PyTorch inference...")

    with torch.no_grad():
        pytorch_logits = model(input_tensor).numpy()

    # Load TFLite model
    print("Loading TFLite model...")

    interpreter = Interpreter(
        model_path=str(MODEL_PATH),
        num_threads=4
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("Input shape:", input_details["shape"])
    print("Output shape:", output_details["shape"])

    input_data = input_tensor.numpy()

    # Convert NCHW to NHWC if necessary
    if tuple(input_details["shape"]) == (
        1, INPUT_SIZE, INPUT_SIZE, 3
    ):
        input_data = input_data.transpose(0, 2, 3, 1)

    elif tuple(input_details["shape"]) != (
        1, 3, INPUT_SIZE, INPUT_SIZE
    ):
        raise ValueError("Unexpected input shape")

    input_data = input_data.astype(
        input_details["dtype"]
    )

    interpreter.set_tensor(
        input_details["index"],
        input_data
    )

    # Warmup
    print("Warming up model...")
    interpreter.invoke()

    # Benchmark inference
    latencies = []

    for i in range(5):

        start = time.perf_counter()
        interpreter.invoke()

        elapsed = (time.perf_counter() - start) * 1000

        latencies.append(elapsed)

        print(f"Run {i + 1}/5: {elapsed:.2f} ms")

    tflite_logits = interpreter.get_tensor(
        output_details["index"]
    )

    # Convert NHWC output to NCHW if necessary
    if tflite_logits.shape == (1, 128, 128, 19):

        tflite_logits = tflite_logits.transpose(
            0, 3, 1, 2
        )

    if tflite_logits.shape != pytorch_logits.shape:
        raise ValueError("Output shapes do not match")

    # Numerical validation
    difference = pytorch_logits - tflite_logits

    mae = np.mean(np.abs(difference))

    rmse = np.sqrt(
        np.mean(difference ** 2)
    )

    max_error = np.max(np.abs(difference))

    # Compare predicted classes
    pytorch_classes = np.argmax(
        pytorch_logits, axis=1
    )[0]

    tflite_classes = np.argmax(
        tflite_logits, axis=1
    )[0]

    agreement = np.mean(
        pytorch_classes == tflite_classes
    ) * 100

    # Compare sidewalk masks
    pytorch_sidewalk = (
        pytorch_classes == SIDEWALK_ID
    )

    tflite_sidewalk = (
        tflite_classes == SIDEWALK_ID
    )

    intersection = np.logical_and(
        pytorch_sidewalk,
        tflite_sidewalk
    ).sum()

    union = np.logical_or(
        pytorch_sidewalk,
        tflite_sidewalk
    ).sum()

    sidewalk_iou = (
        intersection / union
        if union > 0 else float("nan")
    )

    latency = np.mean(latencies)

    print("\n========== VALIDATION RESULTS ==========")

    print(f"Logit MAE: {mae:.6f}")
    print(f"Logit RMSE: {rmse:.6f}")
    print(f"Maximum difference: {max_error:.6f}")
    print(f"Pixel agreement: {agreement:.4f}%")
    print(f"Sidewalk IoU: {sidewalk_iou:.6f}")
    print(f"Average latency: {latency:.2f} ms")
    print(f"FPS: {1000 / latency:.3f}")

    print(
        "Model size:",
        round(MODEL_PATH.stat().st_size / (1024 ** 2), 2),
        "MiB"
    )

    print(
        "Values finite:",
        np.isfinite(tflite_logits).all()
    )

    # Upsample logits to original image resolution
    resized_logits = torch.nn.functional.interpolate(
        torch.from_numpy(tflite_logits),
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False
    )

    segmentation = (
        resized_logits.argmax(dim=1)[0].numpy()
    )

    # Create colored segmentation map
    colored_mask = COLORS[segmentation]

    # Create binary sidewalk mask
    sidewalk_mask = segmentation == SIDEWALK_ID

    # Create green sidewalk overlay
    overlay = np.array(image).copy()

    overlay[sidewalk_mask] = (
        0.5 * overlay[sidewalk_mask] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    print("\nDetected classes:")

    for class_id in np.unique(segmentation):

        percentage = np.mean(
            segmentation == class_id
        ) * 100

        print(
            f"{labels[int(class_id)]}: "
            f"{percentage:.2f}%"
        )

    print(
        f"\nSidewalk coverage: "
        f"{sidewalk_mask.mean() * 100:.2f}%"
    )

    # Save binary mask
    mask_path = BASE_DIR / "sidewalk_mask.png"

    Image.fromarray(
        sidewalk_mask.astype(np.uint8) * 255
    ).save(mask_path)

    # Visualize results
    fig, axes = plt.subplots(
        1, 4, figsize=(20, 6)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(colored_mask)
    axes[1].set_title("Semantic Segmentation")

    axes[2].imshow(
        sidewalk_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Binary Sidewalk Mask")

    axes[3].imshow(overlay)
    axes[3].set_title("Sidewalk Overlay")

    for ax in axes:
        ax.axis("off")

    output_path = (
        BASE_DIR / "segformer_results.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nResults saved to:", output_path)
    print("Binary mask saved to:", mask_path)


if __name__ == "__main__":
    main()