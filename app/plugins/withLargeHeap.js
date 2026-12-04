// Sets android:largeHeap="true" on the <application> tag.
// The depth model (~97 MB) is read into a Java byte array by react-native-fast-tflite,
// which can exceed the default per-app heap limit (~256 MB) alongside the other models.
const { withAndroidManifest, AndroidConfig } = require("expo/config-plugins");

module.exports = function withLargeHeap(config) {
  return withAndroidManifest(config, (cfg) => {
    const app = AndroidConfig.Manifest.getMainApplicationOrThrow(cfg.modResults);
    app.$["android:largeHeap"] = "true";
    return cfg;
  });
};
