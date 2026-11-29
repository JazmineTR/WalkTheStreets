
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
OUTPUT_PATH = Path(__file__).parent / "depth_anything.onnx"


# Wrapper to return only the predicted depth
class DepthModel(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).predicted_depth


def main():

    # Load pretrained model
    print("Loading Depth Anything V2...")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)

    model = DepthModel(model)
    model.eval()

    # Create sample image for conversion
    sample_image = Image.new("RGB", (518, 518))

    inputs = processor(
        images=sample_image,
        return_tensors="pt"
    )

    dummy_input = inputs["pixel_values"]

    print("Input shape:", dummy_input.shape)

    # Test original model
    with torch.no_grad():
        output = model(dummy_input)

    print("Output shape:", output.shape)

    # Export model to ONNX
    print("Exporting model to ONNX...")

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
