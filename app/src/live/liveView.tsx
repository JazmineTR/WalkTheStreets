// The camera screen: connects the vision pipeline (camera thread) to guidance + speech (JS thread).

import { useEffect, useMemo, useRef, useState } from "react";
import { Button, StyleSheet, Text, View } from "react-native";
import { Camera, useCameraDevice, useCameraPermission } from "react-native-vision-camera";
import { Worklets } from "react-native-worklets-core";
import * as Speech from "expo-speech";

import { Box } from "../vision/coco";
import { useVisionPipeline } from "../vision/useVisionPipeline";
import { useTilt } from "../sensors/useTilt";
import { analyzeScene } from "../guidance/scene";
import { Cue, CueSmoother, decideCue } from "../guidance/cues";

export default function LiveView() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice("back");
  const tilt = useTilt();

  // Latest results from the heavy models (updated ~once per second each)
  const depthGridRef = useRef<number[] | null>(null);
  const classGridRef = useRef<number[] | null>(null);

  const smoother = useRef(new CueSmoother());
  const [cue, setCue] = useState<Cue>("clear ahead");

  useEffect(() => {
    if (!hasPermission) requestPermission();
  }, [hasPermission]);

  // ---- Callbacks the camera thread calls (they run on the JS thread) ----
  const onDepth = useMemo(
    () => Worklets.createRunOnJS((g: number[]) => { depthGridRef.current = g; }),
    []
  );
  const onSeg = useMemo(
    () => Worklets.createRunOnJS((g: number[]) => { classGridRef.current = g; }),
    []
  );
  const onBoxes = useMemo(
    () =>
      Worklets.createRunOnJS((boxes: Box[]) => {
        const scene = analyzeScene(boxes, tilt.current, depthGridRef.current, classGridRef.current);
        console.log(
          "boxes:", boxes.map((b) => `${((b.x1 + b.x2) / 2).toFixed(2)},${((b.y1 + b.y2) / 2).toFixed(2)}`).join(" "),
          "| near:", Object.values(scene.near).map((v) => (isFinite(v) ? v.toFixed(1) : "-")).join("/"),
          "| walk:", Object.values(scene.walk).map((v) => v.toFixed(2)).join("/")
        );
        const raw = decideCue(scene);
        const { stable, speak } = smoother.current.update(raw, Date.now());
        setCue(stable);
        if (speak) {
          Speech.stop();
          Speech.speak(speak);
        }
      }),
    []
  );

  const { frameProcessor, modelStates } = useVisionPipeline({ onBoxes, onDepth, onSeg });

  useEffect(() => {
    console.log("models:", JSON.stringify(modelStates));
  }, [modelStates.yolo, modelStates.depth, modelStates.seg]);

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.text}>WalkTheStreets needs camera access</Text>
        <Button title="Grant permission" onPress={requestPermission} />
      </View>
    );
  }

  if (device == null) {
    return (
      <View style={styles.center}>
        <Text style={styles.text}>Looking for the back camera…</Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        frameProcessor={frameProcessor}
      />
      <Text style={styles.cue}>{cue}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "black" },
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24 },
  text: { textAlign: "center", marginBottom: 12 },
  cue: {
    position: "absolute",
    top: 60,
    alignSelf: "center",
    color: "white",
    fontSize: 28,
    fontWeight: "bold",
    backgroundColor: "rgba(0,0,0,0.5)",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
});
