// Turns a bundled test image into the same kind of input the resize plugin gives in live mode:
// a Float32Array of RGB values 0-1, channels-last [size, size, 3].
// (The resize plugin only works on live camera frames, so test mode needs its own path.)

import { Asset } from "expo-asset";
import { manipulateAsync, SaveFormat } from "expo-image-manipulator";
import jpeg from "jpeg-js";

// Get a local file URI for a bundled image (require(...) number)
export async function assetUri(source: number): Promise<string> {
  const asset = Asset.fromModule(source);
  await asset.downloadAsync();
  return asset.localUri ?? asset.uri;
}

// base64 string -> bytes
function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

// Resize the image to size x size (aspect ratio NOT kept, same as live mode), decode to RGB 0-1
export async function loadRgb(uri: string, size: number): Promise<Float32Array> {
  const resized = await manipulateAsync(uri, [{ resize: { width: size, height: size } }], {
    base64: true,
    format: SaveFormat.JPEG,
    compress: 1,
  });
  const { data, width, height } = jpeg.decode(base64ToBytes(resized.base64!), { useTArray: true });

  // RGBA bytes -> RGB floats 0-1
  const out = new Float32Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    out[i * 3] = data[i * 4] / 255;
    out[i * 3 + 1] = data[i * 4 + 1] / 255;
    out[i * 3 + 2] = data[i * 4 + 2] / 255;
  }
  return out;
}
