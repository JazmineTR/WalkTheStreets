
from pathlib import Path
import time

import numpy as np
import torch
import onnx
import onnxruntime as ort

from convert_depth import MODEL_ID, DepthModel
from transformers import AutoModelForDepthEstimation

MODEL_PATH = Path(__file__).parent / "depth_anything.onnx"


def main():

    # Check ONNX model structure
    print("Checking ONNX model...")
    onnx.checker.check_model(str(MODEL_PATH))
    print("ONNX model is valid.")

    # Load original PyTorch model
    print("Loading original PyTorch model...")
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    model = DepthModel(model)
    model.eval()

    # Load converted ONNX model
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    # Generate identical input for both models
    rng = np.random.default_rng(42)

    input_data = rng.normal(
        size=(1, 3, 518, 518)
    ).astype(np.float32)

    # Run PyTorch inference
    start = time.perf_counter()

    with torch.no_grad():
        pytorch_depth = model(
            torch.from_numpy(input_data)
        ).numpy()

    pytorch_time = (time.perf_counter() - start) * 1000

    # Run ONNX inference
    start = time.perf_counter()

    onnx_depth = session.run(
        None,
        {"pixel_values": input_data}
    )[0]

    onnx_time = (time.perf_counter() - start) * 1000

    # Compare predictions
    difference = pytorch_depth - onnx_depth

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))
    max_error = np.max(np.abs(difference))

    print("\n--- Validation Results ---")
    print("PyTorch shape:", pytorch_depth.shape)
    print("ONNX shape:", onnx_depth.shape)

    print(f"MAE: {mae:.6f} m")
    print(f"RMSE: {rmse:.6f} m")
    print(f"Maximum difference: {max_error:.6f} m")

    print(f"PyTorch latency: {pytorch_time:.2f} ms")
    print(f"ONNX latency: {onnx_time:.2f} ms")

    print("PyTorch values finite:", np.isfinite(pytorch_depth).all())
    print("ONNX values finite:", np.isfinite(onnx_depth).all())

    print(
        "ONNX model size:",
        round(MODEL_PATH.stat().st_size / (1024 ** 2), 2),
        "MiB"
    )


if __name__ == "__main__":
    main()
