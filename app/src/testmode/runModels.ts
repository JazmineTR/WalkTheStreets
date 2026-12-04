// The same model steps as the live frame processor, written as normal functions.
// Test mode runs on the normal JS thread, so helper functions are fine here
// (the worklet restrictions only apply inside the frame processor).
//
// Keep this in sync with src/vision/useVisionPipeline.ts if you change preprocessing or decoding.

import type { TensorflowModel } from "react-native-fast-tflite";
import { Box, OBSTACLE_IDS } from "../vision/coco";
import {
  YOLO_INPUT, DEPTH_INPUT, SEG_OUTPUT, SEG_CLASSES, MEAN, STD, GRID,
} from "../vision/sceneConfig";

// YOLO26n: channels-first input [1,3,H,W], NMS-free output [1,300,6]
export function yoloDetect(model: TensorflowModel, rgb: Float32Array, minScore = 0.4): Box[] {
  const HW = YOLO_INPUT * YOLO_INPUT;
  const chw = new Float32Array(3 * HW);
  for (let i = 0; i < HW; i++) {
    chw[i] = rgb[i * 3];
    chw[HW + i] = rgb[i * 3 + 1];
    chw[2 * HW + i] = rgb[i * 3 + 2];
  }
  const out = new Float32Array(model.runSync([chw.buffer])[0]!);

  const boxes: Box[] = [];
  for (let i = 0; i < out.length / 6; i++) {
    const o = i * 6;
    const score = out[o + 4];
    const cls = Math.round(out[o + 5]);
    if (score < minScore || !OBSTACLE_IDS.includes(cls)) continue;
    boxes.push({
      x1: out[o] / YOLO_INPUT,
      y1: out[o + 1] / YOLO_INPUT,
      x2: out[o + 2] / YOLO_INPUT,
      y2: out[o + 3] / YOLO_INPUT,
      score,
      cls,
    });
  }
  return boxes;
}

// ImageNet normalization, channels-last (for Depth Anything and SegFormer)
function normalize(rgb: Float32Array): Float32Array<ArrayBuffer> {
  const inp = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i++) {
    const c = i % 3;
    inp[i] = (rgb[i] - MEAN[c]) / STD[c];
  }
  return inp;
}

// Depth Anything (metric): returns a GRID x GRID depth grid in meters
export function depthGrid(model: TensorflowModel, rgb: Float32Array): number[] {
  const inp = normalize(rgb);
  const d = new Float32Array(model.runSync([inp.buffer])[0]!);
  const grid: number[] = [];
  for (let gy = 0; gy < GRID; gy++) {
    for (let gx = 0; gx < GRID; gx++) {
      const y = Math.floor(((gy + 0.5) * DEPTH_INPUT) / GRID);
      const x = Math.floor(((gx + 0.5) * DEPTH_INPUT) / GRID);
      grid.push(d[y * DEPTH_INPUT + x]);
    }
  }
  return grid;
}

// SegFormer: returns a GRID x GRID grid of Cityscapes class IDs
export function segGrid(model: TensorflowModel, rgb: Float32Array): number[] {
  const inp = normalize(rgb);
  const logits = new Float32Array(model.runSync([inp.buffer])[0]!);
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
  return grid;
}
