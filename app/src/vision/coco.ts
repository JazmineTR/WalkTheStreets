// COCO class names (YOLO26n was trained on COCO)
export const COCO = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
  "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie",
  "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
  "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
  "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
  "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

// COCO class IDs that count as obstacles for a pedestrian. Everything else is ignored.
export const OBSTACLE_IDS = [
  0,  // person
  1,  // bicycle
  2,  // car
  3,  // motorcycle
  5,  // bus
  7,  // truck
  9,  // traffic light
  10, // fire hydrant
  11, // stop sign
  12, // parking meter
  13, // bench
  15, // cat
  16, // dog
  24, // backpack
  28, // suitcase
  56, // chair
  57, // couch
  58, // potted plant
  60, // dining table
];

// One YOLO detection. Coordinates are 0-1 fractions of the frame.
export type Box = { x1: number; y1: number; x2: number; y2: number; score: number; cls: number };
