// Switches between Live mode (camera) and Test mode (saved images).
// Only one is mounted at a time, so the other's models are released from memory.

import { useState } from "react";
import { StyleSheet, Text, TouchableOpacity, View } from "react-native";
import LiveView from "../live/liveView";
import TestRunner from "../testmode/TestRunner";

export default function App() {
  const [mode, setMode] = useState<"live" | "test">("live");

  return (
    <View style={styles.container}>
      {mode === "live" ? <LiveView /> : <TestRunner />}
      <View style={styles.switcher}>
        {(["live", "test"] as const).map((m) => (
          <TouchableOpacity
            key={m}
            onPress={() => setMode(m)}
            style={[styles.tab, mode === m && styles.tabActive]}
          >
            <Text style={styles.tabText}>{m === "live" ? "Live" : "Test"}</Text>
          </TouchableOpacity>
        ))}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "black" },
  switcher: {
    position: "absolute", bottom: 40, alignSelf: "center",
    flexDirection: "row", backgroundColor: "rgba(0,0,0,0.6)", borderRadius: 20, padding: 4,
  },
  tab: { paddingHorizontal: 20, paddingVertical: 8, borderRadius: 16 },
  tabActive: { backgroundColor: "rgba(255,255,255,0.3)" },
  tabText: { color: "white", fontWeight: "bold", fontSize: 16 },
});
