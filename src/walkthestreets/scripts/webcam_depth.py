import time

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# might need to switch to depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf
# for the purpose of outdoor depth estimation
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
MAX_DEPTH_M = 5.0


def estimate_depth(frame_bgr, processor, model):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.inference_mode():
        depth = model(**inputs).predicted_depth  # (1, h', w')
        h, w = frame_bgr.shape[:2]
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        )
    return depth.squeeze().numpy()


def colorize(depth_m):
    """Near = bright, far = dark, on a fixed 0..MAX_DEPTH_M scale."""
    near = 1.0 - np.clip(depth_m / MAX_DEPTH_M, 0, 1)
    return cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def main():
    # Load the model 
    print("Loading model...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    model.eval()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("Couldn't open the camera")

    print("Running. Press q in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped returning frames")
            break

        start = time.perf_counter()
        depth = estimate_depth(frame, processor, model)
        fps = 1.0 / (time.perf_counter() - start)

        depth_view = colorize(depth)
        cv2.putText(frame, f"{fps:.1f} fps", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(depth_view, f"nearest: {depth.min():.2f} m", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("camera | depth (q to quit)", np.hstack([frame, depth_view]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()