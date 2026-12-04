// Settings shared by the vision pipeline (camera thread) and the guidance code

// Model files in assets/models
export const YOLO_INPUT = 320;   // YOLO26n LiteRT, NMS-free:
export const DEPTH_INPUT = 280;  // Depth Anything V2 Metric Outdoor Small
export const SEG_INPUT = 512;    // SegFormer-B0 Cityscapes
export const SEG_OUTPUT = 128;
export const SEG_CLASSES = 19;

// How often each model runs (ms)
export const YOLO_INTERVAL_MS = 200;  // ~5 fps
export const HEAVY_INTERVAL_MS = 500; 

// Turn the heavy models on/off
export const USE_DEPTH = true;
export const USE_SEGMENTATION = true;

// ImageNet normalization for Depth Anything and SegFormer: (x - mean) / std, x in 0-1
export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];

export const GRID = 32;

// Cityscapes class IDs.
export const WALKABLE_CLASSES = [0, 1];          // road, sidewalk
export const SEG_OBSTACLE_CLASSES = [3, 4, 5, 7, 8]; // wall, fence, pole, traffic sign, vegetation