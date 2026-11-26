import { useEffect } from "react";
import { Button, StyleSheet, Text, View } from "react-native";
import { useTensorflowModel } from "react-native-fast-tflite";
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from "react-native-vision-camera";

export default function App() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice("back");

  const yolo = useTensorflowModel(require("../../assets/models/yolo26n.tflite"), []);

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
      <Camera style={StyleSheet.absoluteFill} device={device} isActive={true} />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "black" },
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24 },
  text: { textAlign: "center", marginBottom: 12 },
});