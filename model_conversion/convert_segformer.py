
from pathlib import Path

import torch
from transformers import AutoModelForSemanticSegmentation

MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

INPUT_SIZE = 512

OUTPUT_PATH = Path(__file__).parent / "segformer.onnx"


class SegmentationModel(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):

        output = self.model(
            pixel_values=pixel_values
        )

        return output.logits


def main():

    print("Loading SegFormer B0...")

    original_model = (
        AutoModelForSemanticSegmentation.from_pretrained(
            MODEL_ID
        )
    )

    print("\nSegmentation classes:")

    for class_id, label in original_model.config.id2label.items():
        print(f"{class_id}: {label}")

    model = SegmentationModel(original_model)

    model.eval()

    # Create sample input
    dummy_input = torch.zeros(
        1, 3, INPUT_SIZE, INPUT_SIZE
    )

    print("\nInput shape:", dummy_input.shape)

    # Test model before exporting
    with torch.no_grad():

        output = model(dummy_input)

    print("Output shape:", output.shape)

    # Export model to ONNX
    print("\nExporting SegFormer to ONNX...")

    torch.onnx.export(
        model,
        dummy_input,
        str(OUTPUT_PATH),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False
    )

    print("Model saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
