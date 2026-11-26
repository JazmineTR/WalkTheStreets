import { useEffect } from "react";
import { Button, StyleSheet, Text, View } from "react-native";
import { useTensorflowModel } from "react-native-fast-tflite";
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameProcessor,
} from "react-native-vision-camera";
import { useSharedValue } from "react-native-worklets-core";
import { useResizePlugin } from "vision-camera-resize-plugin";

// List was copy and pasted for now but TODO: refine the list with the
const COCO = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
  "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse",
  "sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie",
  "suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove",
  "skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon",
  "bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut",
  "cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
  "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book",
  "clock","vase","scissors","teddy bear","hair drier","toothbrush"];

  type Box = { x1: number; y1: number; x2: number; y2: number; score: number; cls: number };

export default function App() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice("back");

  const yolo = useTensorflowModel(require("../../assets/models/yolo26n.tflite"));

  const model = yolo.state === "loaded" ? yolo.model : undefined;
  const { resize } = useResizePlugin();
  const lastRun = useSharedValue(0); // time of the last YOLO run, in ms

  const frameProcessor = useFrameProcessor(
    (frame) => {
      "worklet";
      if (model == null) return;

      // Throttle: only run about 5 times per second (every 200 ms)
      const now = Date.now();
      if (now - lastRun.value < 200) return;
      lastRun.value = now;

      const input = resize(frame, {
        scale: { width: 320, height: 320 },
        pixelFormat: "rgb",
        dataType: "float32",
      });

      // Rearrange since input is channel first
      const HW = 320 * 320;
      const chw = new Float32Array(3 * HW);
      for (let i = 0; i < HW; i++) {
        chw[i] = input[i * 3];              // red plane
        chw[HW + i] = input[i * 3 + 1];     // green plane
        chw[2 * HW + i] = input[i * 3 + 2]; // blue plane
      }

      const outputs = model.runSync([chw]);
      const out = outputs[0] as Float32Array;
      console.log("output length:", out.length);
     
      const boxes: Box[] = [];
      for (let i = 0; i < out.length / 6; i++) {
        const o = i * 6;
        const score = out[o + 4];
        if (score < 0.4) continue;
        boxes.push({
          x1: out[o] / 320, y1: out[o + 1] / 320,
          x2: out[o + 2] / 320, y2: out[o + 3] / 320,
          score, cls: Math.round(out[o + 5]),
        });
      }

      const summary = boxes
        .slice(0, 5)
        .map((b) => `${COCO[b.cls]} ${(b.score * 100).toFixed(0)}% x=${((b.x1 + b.x2) / 2).toFixed(2)}`)
        .join(" | ");
      console.log(`${boxes.length} objects: ${summary}`);
    },
    [model]
  );

  // Ask for camera permission once when the screen opens
  useEffect(() => {
    if (!hasPermission) requestPermission();
  }, [hasPermission]);

 useEffect(() => {
    console.log("YOLO state:", yolo.state);
    if (yolo.state === "loaded") {
      console.log("inputs:", JSON.stringify(yolo.model.inputs));
      console.log("outputs:", JSON.stringify(yolo.model.outputs));
    }
    if (yolo.state === "error") {
      console.log("YOLO error:", yolo.error);
    }
  }, [yolo.state]);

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
      <Camera style={StyleSheet.absoluteFill} device={device} isActive={true} frameProcessor={frameProcessor} />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "black" },
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24 },
  text: { textAlign: "center", marginBottom: 12 },
});