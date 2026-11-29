
from pathlib import Path
import time

import numpy as np
import torch

from tensorflow.lite.python.interpreter import Interpreter
from transformers import AutoModelForDepthEstimation
from convert_depth import MODEL_ID, DepthModel

MODEL_DIR = Path(__file__).parent / "depth_tflite"


def validate_model(model_path, input_data, pytorch_depth):

    print(f"\n--- {model_path.name} ---")

    # Load TFLite model with four CPU threads
    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=4
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("Input shape:", input_details["shape"])
    print("Input dtype:", input_details["dtype"])
    print("Output shape:", output_details["shape"])

    # Convert input layout if required
    input_shape = tuple(input_details["shape"])

    if input_shape == (1, 518, 518, 3):
        tflite_input = input_data.transpose(0, 2, 3, 1)
    elif input_shape == (1, 3, 518, 518):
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

    # Warm up model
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

    tflite_depth = interpreter.get_tensor(
        output_details["index"]
    )

    # Remove singleton dimensions
    tflite_depth = np.squeeze(tflite_depth)
    reference_depth = np.squeeze(pytorch_depth)

    if tflite_depth.shape != reference_depth.shape:
        raise ValueError("Output shapes do not match")

    # Compare predictions
    difference = reference_depth - tflite_depth

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))
    max_error = np.max(np.abs(difference))
    average_latency = np.mean(latencies)

    print("\nValidation results:")
    print(f"MAE: {mae:.6f} m")
    print(f"RMSE: {rmse:.6f} m")
    print(f"Maximum difference: {max_error:.6f} m")
    print(f"Average latency: {average_latency:.2f} ms")
    print(f"FPS: {1000 / average_latency:.3f}")
    print("Values finite:", np.isfinite(tflite_depth).all())

    print(
        "Model size:",
        round(model_path.stat().st_size / (1024 ** 2), 2),
        "MiB"
    )


def main():

    print("Loading original PyTorch model...")

    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID
    )

    model = DepthModel(model)
    model.eval()

    # Same input as previous validation tests
    rng = np.random.default_rng(42)

    input_data = rng.normal(
        size=(1, 3, 518, 518)
    ).astype(np.float32)

    with torch.no_grad():
        pytorch_depth = model(
            torch.from_numpy(input_data)
        ).numpy()

    # Validate working direct Float32 model
    validate_model(
        MODEL_DIR / "depth_anything_float32.tflite",
        input_data,
        pytorch_depth
    )


if __name__ == "__main__":
    main()
