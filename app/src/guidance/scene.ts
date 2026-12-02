// Combines YOLO boxes, the depth grid, and the segmentation grid into per-column summaries.
// Runs on the normal JS thread, so normal functions are fine here.
//
// UPDATED for test mode: analyzeScene takes an optional camera height, and
// obstacleDistance() is exported so test mode can log a distance for every box.

import { GRID, WALKABLE_CLASSES, SEG_OBSTACLE_CLASSES } from "../vision/sceneConfig";
import { Box } from "../vision/coco";
import { groundDistance, CAMERA_HEIGHT_M } from "./geometry";

export type Col = "left" | "center" | "right";
export const COLS: Col[] = ["left", "center", "right"];

export type Scene = {
  near: Record<Col, number>; // nearest obstacle in each column, meters
  walk: Record<Col, number>; // walkable fraction of each column's lower half, 0-1
};

const colOf = (x: number): Col => (x < 1 / 3 ? "left" : x < 2 / 3 ? "center" : "right");

// Median depth of the grid cells inside a box, or null if the box covers no cell centers
function boxDepth(b: Box, depth: number[]): number | null {
  const vals: number[] = [];
  for (let gy = 0; gy < GRID; gy++) {
    const y = (gy + 0.5) / GRID;
    if (y < b.y1 || y > b.y2) continue;
    for (let gx = 0; gx < GRID; gx++) {
      const x = (gx + 0.5) / GRID;
      if (x >= b.x1 && x <= b.x2) vals.push(depth[gy * GRID + gx]);
    }
  }
  if (vals.length === 0) return null;
  vals.sort((a, c) => a - c);
  return vals[Math.floor(vals.length / 2)];
}

// Distance to one detected obstacle: depth model if available, otherwise ground-plane geometry
export function obstacleDistance(
  b: Box,
  tiltRad: number,
  depth: number[] | null,
  cameraHeightM = CAMERA_HEIGHT_M
): number {
  return (depth && boxDepth(b, depth)) ?? groundDistance(b.y2, tiltRad, cameraHeightM);
}

export function analyzeScene(
  boxes: Box[],
  tiltRad: number,
  depth: number[] | null,   // latest depth grid (meters), or null if not available
  classes: number[] | null, // latest segmentation grid (class IDs), or null
  cameraHeightM = CAMERA_HEIGHT_M
): Scene {
  const near: Record<Col, number> = { left: Infinity, center: Infinity, right: Infinity };
  const walk: Record<Col, number> = { left: 1, center: 1, right: 1 }; // assume walkable without SegFormer

  // 1. YOLO obstacles
  for (const b of boxes) {
    const d = obstacleDistance(b, tiltRad, depth, cameraHeightM);
    const col = colOf((b.x1 + b.x2) / 2);
    near[col] = Math.min(near[col], d);
  }

  // 2. SegFormer: walkable fraction, plus poles/signs/fences/walls that YOLO can't detect
  if (classes) {
    const total: Record<Col, number> = { left: 0, center: 0, right: 0 };
    const walkable: Record<Col, number> = { left: 0, center: 0, right: 0 };
    for (let gy = GRID / 2; gy < GRID; gy++) { // bottom half of the frame = the path ahead
      for (let gx = 0; gx < GRID; gx++) {
        const idx = gy * GRID + gx;
        const col = colOf((gx + 0.5) / GRID);
        total[col]++;
        if (WALKABLE_CLASSES.includes(classes[idx])) walkable[col]++;
        if (depth && SEG_OBSTACLE_CLASSES.includes(classes[idx])) {
          near[col] = Math.min(near[col], depth[idx]);
        }
      }
    }
    for (const c of COLS) walk[c] = walkable[c] / total[c];
  }

  return { near, walk };
}
