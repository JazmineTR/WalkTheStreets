
from pathlib import Path
import time

import numpy as np
import torch

from tensorflow.lite.python.interpreter import Interpreter
from transformers import AutoModelForDepthEstimation
from convert_depth import MODEL_ID, DepthModel

BASE_DIR = Path(__file__).parent


def validate_model(model_path, input_size, model):

    print(f"\n--- {input_size} x {input_size} ---")

    # Generate reproducible test input
    rng = np.random.default_rng(42)

    input_data = rng.normal(
        size=(1, 3, input_size, input_size)
    ).astype(np.float32)

    # Original PyTorch prediction
    with torch.no_grad():
        pytorch_depth = model(
            torch.from_numpy(input_data)
        ).numpy()

    # Load TFLite model
    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=4
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("Input shape:", input_details["shape"])
    print("Output shape:", output_details["shape"])

    # Adjust input layout
    input_shape = tuple(input_details["shape"])

    if input_shape == (1, input_size, input_size, 3):
        tflite_input = input_data.transpose(0, 2, 3, 1)

    elif input_shape == (1, 3, input_size, input_size):
        tflite_input = input_data

    else:
        raise ValueError(f"Unexpected input shape: {input_shape}")

    tflite_input = tflite_input.astype(
        input_details["dtype"]
    )

    interpreter.set_tensor(
        input_details["index"],
        tflite_input
    )

    # Warmup
    print("Warming up model...")
    interpreter.invoke()

    # Measure inference latency
    latencies = []

    for i in range(5):

        start = time.perf_counter()
        interpreter.invoke()

        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

        print(f"Run {i + 1}/5: {elapsed:.2f} ms")

    # Retrieve predictions
    tflite_depth = interpreter.get_tensor(
        output_details["index"]
    )

    tflite_depth = np.squeeze(tflite_depth)
    pytorch_depth = np.squeeze(pytorch_depth)

    if tflite_depth.shape != pytorch_depth.shape:
        raise ValueError("Output shapes do not match")

    # Calculate conversion error
    difference = pytorch_depth - tflite_depth

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))
    max_error = np.max(np.abs(difference))

    latency = np.mean(latencies)
    fps = 1000 / latency

    model_size = model_path.stat().st_size / (1024 ** 2)

    print("\nValidation results:")
    print(f"MAE: {mae:.6f} m")
    print(f"RMSE: {rmse:.6f} m")
    print(f"Maximum difference: {max_error:.6f} m")
    print(f"Average latency: {latency:.2f} ms")
    print(f"FPS: {fps:.3f}")
    print(f"Model size: {model_size:.2f} MiB")
    print("Values finite:", np.isfinite(tflite_depth).all())

    return latency


def main():

    print("Loading original PyTorch model...")

    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID
    )

    model = DepthModel(model)
    model.eval()

    latency_518 = validate_model(
        BASE_DIR / "depth_tflite" /
        "depth_anything_float32.tflite",
        518,
        model
    )

    latency_280 = validate_model(
        BASE_DIR / "depth_tflite_280" /
        "depth_anything_280_float32.tflite",
        280,
        model
    )

    speedup = latency_518 / latency_280

    reduction = (
        1 - latency_280 / latency_518
    ) * 100

    print("\n========== FINAL COMPARISON ==========")
    print(f"518x518 latency: {latency_518:.2f} ms")
    print(f"280x280 latency: {latency_280:.2f} ms")
    print(f"518x518 FPS: {1000 / latency_518:.3f}")
    print(f"280x280 FPS: {1000 / latency_280:.3f}")
    print(f"Speed improvement: {speedup:.2f}x")
    print(f"Latency reduction: {reduction:.2f}%")


if __name__ == "__main__":
    main()
