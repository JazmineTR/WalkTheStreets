// Loads the three models and returns the frame processor.

import { useFrameProcessor } from "react-native-vision-camera";
import { useSharedValue } from "react-native-worklets-core";
import { useResizePlugin } from "vision-camera-resize-plugin";
import { useTensorflowModel } from "react-native-fast-tflite";
import { Box, OBSTACLE_IDS } from "./coco";
import {
  YOLO_INPUT, DEPTH_INPUT, SEG_INPUT, SEG_OUTPUT, SEG_CLASSES,
  YOLO_INTERVAL_MS, HEAVY_INTERVAL_MS, USE_DEPTH, USE_SEGMENTATION,
  MEAN, STD, GRID,
} from "./sceneConfig";

type Callbacks = {
  onBoxes: (boxes: Box[]) => void;   
  onDepth: (grid: number[]) => void;
  onSeg: (grid: number[]) => void;   
};

export function useVisionPipeline({ onBoxes, onDepth, onSeg }: Callbacks) {
  const yoloM = useTensorflowModel(require("../../assets/models/yolo26n.tflite"));
  const depthM = useTensorflowModel(require("../../assets/models/depth_anything_280_float32.tflite"));
  const segM = useTensorflowModel(require("../../assets/models/segformer_float32.tflite"), "android-gpu");

  const yolo = yoloM.state === "loaded" ? yoloM.model : undefined;
  const depth = USE_DEPTH && depthM.state === "loaded" ? depthM.model : undefined;
  const seg = USE_SEGMENTATION && segM.state === "loaded" ? segM.model : undefined;

  const { resize } = useResizePlugin();
  const lastYolo = useSharedValue(0);
  const lastHeavy = useSharedValue(0);
  const heavyTurn = useSharedValue(0); // 0 = depth next, 1 = SegFormer next

  const frameProcessor = useFrameProcessor(
    (frame) => {
      "worklet";
      const now = Date.now();

      // YOLO: ~5x per second 
      if (yolo != null && now - lastYolo.value >= YOLO_INTERVAL_MS) {
        lastYolo.value = now;

        const img = resize(frame, {
          scale: { width: YOLO_INPUT, height: YOLO_INPUT },
          pixelFormat: "rgb",
          dataType: "float32", // 0-1
          rotation: "90deg",
        });

        // YOLO26n expects channels-first [1, 3, H, W]; the resize plugin gives [H, W, 3]
        const HW = YOLO_INPUT * YOLO_INPUT;
        const chw = new Float32Array(3 * HW);
        for (let i = 0; i < HW; i++) {
          chw[i] = img[i * 3];
          chw[HW + i] = img[i * 3 + 1];
          chw[2 * HW + i] = img[i * 3 + 2];
        }
        
        const out = yolo.runSync([chw])[0] as Float32Array; 

        const boxes: Box[] = [];
        for (let i = 0; i < out.length / 6; i++) {
          const o = i * 6;
          const score = out[o + 4];
          const cls = Math.round(out[o + 5]);
          if (score < 0.4 || !OBSTACLE_IDS.includes(cls)) continue;
          boxes.push({
            x1: out[o] / YOLO_INPUT,
            y1: out[o + 1] / YOLO_INPUT,
            x2: out[o + 2] / YOLO_INPUT,
            y2: out[o + 3] / YOLO_INPUT,
            score,
            cls,
          });
        }
        onBoxes(boxes);
      }

      // ========== Depth or SegFormer, alternating ==========
      else if (now - lastHeavy.value >= HEAVY_INTERVAL_MS) {
        lastHeavy.value = now;
        const turn = heavyTurn.value;
        heavyTurn.value = 1 - turn;

        if (turn === 0 && depth != null) {
          // ---- Depth Anything: NHWC, ImageNet-normalized, output in meters ----
          const img = resize(frame, {
            scale: { width: DEPTH_INPUT, height: DEPTH_INPUT },
            pixelFormat: "rgb",
            dataType: "float32",
            rotation: "90deg",
          });
          const inp = new Float32Array(img.length);
          for (let i = 0; i < img.length; i++) {
            const c = i % 3;
            inp[i] = (img[i] - MEAN[c]) / STD[c];
          }

          const d = depth.runSync([inp])[0] as Float32Array; // DEPTH_INPUT^2 values, meters

          const grid: number[] = [];
          for (let gy = 0; gy < GRID; gy++) {
            for (let gx = 0; gx < GRID; gx++) {
              const y = Math.floor(((gy + 0.5) * DEPTH_INPUT) / GRID);
              const x = Math.floor(((gx + 0.5) * DEPTH_INPUT) / GRID);
              grid.push(d[y * DEPTH_INPUT + x]);
            }
          }
          onDepth(grid);
        } else if (turn === 1 && seg != null) {
          // ---- SegFormer: NHWC, ImageNet-normalized, output logits [128,128,19] ----
          const img = resize(frame, {
            scale: { width: SEG_INPUT, height: SEG_INPUT },
            pixelFormat: "rgb",
            dataType: "float32",
            rotation: "90deg",
          });
          const inp = new Float32Array(img.length);
          for (let i = 0; i < img.length; i++) {
            const c = i % 3;
            inp[i] = (img[i] - MEAN[c]) / STD[c];
          }
        
          const logits = seg.runSync([inp])[0] as Float32Array;
          
          const grid: number[] = [];
          for (let gy = 0; gy < GRID; gy++) {
            for (let gx = 0; gx < GRID; gx++) {
              const y = Math.floor(((gy + 0.5) * SEG_OUTPUT) / GRID);
              const x = Math.floor(((gx + 0.5) * SEG_OUTPUT) / GRID);
              const base = (y * SEG_OUTPUT + x) * SEG_CLASSES;
              let best = -1e9;
              let cls = 0;
              for (let c = 0; c < SEG_CLASSES; c++) {
                if (logits[base + c] > best) {
                  best = logits[base + c];
                  cls = c;
                }
              }
              grid.push(cls);
            }
          }
          onSeg(grid);
        }
      }
    },
    [yolo, depth, seg, onBoxes, onDepth, onSeg]
  );

  return {
    frameProcessor,
    modelStates: { yolo: yoloM.state, depth: depthM.state, seg: segM.state },
  };
}
