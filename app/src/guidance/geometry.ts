// Ground-plane geometry: distance to where an object touches the floor,
// from the phone's height and tilt. Used when depth isn't available.

export const CAMERA_HEIGHT_M = 1.3; // phone at chest height: measure yours
export const WARN_M = 3;            // warn about obstacles closer than this
const VFOV_DEG = 65;                // approximate vertical field of view of the phone camera

// y2 = bottom edge of a box (0 = top of frame, 1 = bottom). tiltRad = downward tilt.
export function groundDistance(y2: number, tiltRad: number, h = CAMERA_HEIGHT_M): number {
  const f = 0.5 / Math.tan((VFOV_DEG * Math.PI) / 180 / 2);
  const angle = tiltRad + Math.atan((y2 - 0.5) / f);
  return angle > 0.01 ? h / Math.tan(angle) : Infinity; // above the horizon = far away
}
