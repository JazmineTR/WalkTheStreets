// Test mode: runs every bundled test image through the same pipeline as live mode
// and writes one JSON line per frame in Teammate 3's evaluation format.

import { useState } from "react";
import { Button, ScrollView, StyleSheet, Text, View } from "react-native";
import { useTensorflowModel } from "react-native-fast-tflite";
import { Platform } from "react-native";
import { File, Paths } from "expo-file-system";
import * as Sharing from "expo-sharing";

import { TEST_ITEMS } from "./manifest";
import { assetUri, loadRgb } from "./imageToRgb";
import { yoloDetect, depthGrid, segGrid } from "./runModels";
import { COCO } from "../vision/coco";
import { YOLO_INPUT, DEPTH_INPUT, SEG_INPUT, WALKABLE_CLASSES, GRID } from "../vision/sceneConfig";
import { analyzeScene, obstacleDistance } from "../guidance/scene";
import { CueSmoother, decideCue } from "../guidance/cues";

// Test mode can use depth even though live mode doesn't: speed doesn't matter here.
const TEST_USE_DEPTH = true;
const TEST_USE_SEGMENTATION = true;
// Frames are assumed to be ~1 s apart (extracted at 1 fps) for the cue smoother's timing
const FRAME_INTERVAL_MS = 1000;

export default function TestRunner() {
  const yoloM = useTensorflowModel(require("../../assets/models/yolo26n.tflite"), []);
  const segM = useTensorflowModel(require("../../assets/models/segformer_float32.tflite"), 
                                  Platform.OS === "android" ? ["android-gpu"] : []);
  const depthM = useTensorflowModel(require("../../assets/models/depth_anything_280_float32.tflite"), []);

  const [status, setStatus] = useState("Ready");
  const [running, setRunning] = useState(false);
  const [logFile, setLogFile] = useState<File | null>(null);

  const ready =
    yoloM.state === "loaded" &&
    (!TEST_USE_SEGMENTATION || segM.state === "loaded") &&
    (!TEST_USE_DEPTH || depthM.state === "loaded");

  async function run() {
    if (!ready || yoloM.state !== "loaded") return;
    setRunning(true);

    const file = new File(Paths.document, `test_log_${Date.now()}.jsonl`);
    file.create({ overwrite: true });
    const lines: string[] = [];

    let smoother = new CueSmoother();
    let currentSeq = "";
    let seqFrame = 0;

    for (let i = 0; i < TEST_ITEMS.length; i++) {
      const item = TEST_ITEMS[i];
      setStatus(`Frame ${i + 1} / ${TEST_ITEMS.length}: ${item.sequenceId}/${item.frameId}`);
      await new Promise((r) => setTimeout(r, 0)); // let the screen update

      // New sequence -> fresh smoother (cue history shouldn't leak between clips)
      if (item.sequenceId !== currentSeq) {
        smoother = new CueSmoother();
        currentSeq = item.sequenceId;
        seqFrame = 0;
      }

      try {
        const uri = await assetUri(item.source);
        const t0 = Date.now();

        // ---- Models (same steps as live mode) ----
        const yoloRgb = await loadRgb(uri, YOLO_INPUT);
        const tY = Date.now();
        const boxes = yoloDetect(yoloM.model, yoloRgb);
        const yoloMs = Date.now() - tY;

        let seg: number[] | null = null;
        let segMs: number | null = null;
        if (TEST_USE_SEGMENTATION && segM.state === "loaded") {
          const rgb = await loadRgb(uri, SEG_INPUT);
          const tS = Date.now();
          seg = segGrid(segM.model, rgb);
          segMs = Date.now() - tS;
        }

        let depth: number[] | null = null;
        let depthMs: number | null = null;

        if (TEST_USE_DEPTH && depthM.state === "loaded") {
          const rgb = await loadRgb(uri, DEPTH_INPUT);
          const tD = Date.now();
          depth = depthGrid(depthM.model, rgb);
          depthMs = Date.now() - tD;
        
        }

        // ---- Guidance (same code as live mode) ----
        const tilt = (item.tiltDeg * Math.PI) / 180;
        const scene = analyzeScene(boxes, tilt, depth, seg, item.cameraHeightM);
        const cueRaw = decideCue(scene);
        const { stable } = smoother.update(cueRaw, seqFrame * FRAME_INTERVAL_MS + 100000);
        seqFrame++;

        const latency = Date.now() - t0;

        // ---- One record in Teammate 3's format ----
        const record = {
          sequence_id: item.sequenceId,
          frame_id: item.frameId,
          // GRID x GRID, row-major. mask: 1 = walkable (road/sidewalk), 0 = not. depth_m: meters.
          grid_size: GRID,
          seg_classes: seg,
          mask: seg ? seg.map((c) => (WALKABLE_CLASSES.includes(c) ? 1 : 0)) : null,
          depth_m: depth,
          obstacles: boxes.map((b) => ({
            class: COCO[b.cls],
            box: [b.x1, b.y1, b.x2, b.y2], // normalized 0-1
            score: b.score,
            dist_m: obstacleDistance(b, tilt, depth, item.cameraHeightM), // Infinity -> null in JSON
          })),
          cue: stable,
          cue_raw: cueRaw,
          walkability: scene.walk,
          nearest_obstacle_m: {
            left: Number.isFinite(scene.near.left)
              ? scene.near.left : null,
            center: Number.isFinite(scene.near.center)
              ? scene.near.center : null,
            right: Number.isFinite(scene.near.right)
              ? scene.near.right : null,
          },
          latency_ms: latency,
          model_ms: { yolo: yoloMs, seg: segMs, depth: depthMs },
          distance_source: depth ? "depth_anything" : "ground_plane",
        };
        lines.push(JSON.stringify(record));
      } catch (e) {
        lines.push(JSON.stringify({
          sequence_id: item.sequenceId, frame_id: item.frameId, error: String(e),
        }));
      }

      // Save every 10 frames so a crash doesn't lose everything
      if (i % 10 === 9) file.write(lines.join("\n") + "\n");
    }

    file.write(lines.join("\n") + "\n");
    setLogFile(file);
    setStatus(`Done: ${TEST_ITEMS.length} frames written to ${file.name}`);
    setRunning(false);
  }

  async function exportLog() {
    if (logFile) await Sharing.shareAsync(logFile.uri);
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Test mode</Text>
      <Text>Test images: {TEST_ITEMS.length}</Text>
      <Text>
        Models: yolo {yoloM.state},
        seg {TEST_USE_SEGMENTATION ? segM.state : "off"},
        depth {TEST_USE_DEPTH ? depthM.state : "off"}
      </Text>
      <View style={styles.space} />
      <Button title={running ? "Running…" : "Run test"} onPress={run} disabled={!ready || running} />
      <View style={styles.space} />
      <Text>{status}</Text>
      <View style={styles.space} />
      <Button title="Export log" onPress={exportLog} disabled={!logFile || running} />
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 24, paddingTop: 80, paddingBottom: 120, backgroundColor: "white", flexGrow: 1 },
  title: { fontSize: 24, fontWeight: "bold", marginBottom: 12 },
  space: { height: 16 },
});