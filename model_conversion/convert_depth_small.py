
from pathlib import Path

import torch
from transformers import AutoModelForDepthEstimation

from convert_depth import MODEL_ID, DepthModel

INPUT_SIZE = 280

OUTPUT_PATH = (
    Path(__file__).parent / "depth_anything_280.onnx"
)


def main():

    print("Loading Depth Anything V2...")

    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID
    )

    model = DepthModel(model)
    model.eval()

    # Create smaller input tensor
    dummy_input = torch.zeros(
        1, 3, INPUT_SIZE, INPUT_SIZE
    )

    print("Input shape:", dummy_input.shape)

    # Test model before exporting
    with torch.no_grad():
        output = model(dummy_input)

    print("Output shape:", output.shape)

    # Export smaller model to ONNX
    print("Exporting 280x280 model to ONNX...")

    torch.onnx.export(
        model,
        dummy_input,
        str(OUTPUT_PATH),
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        dynamo=False
    )

    print("Model saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
