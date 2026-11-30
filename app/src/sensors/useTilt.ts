// Reads the phone's downward tilt (radians) from the accelerometer.
// Upright phone ~ 0, pointed at the floor ~ larger, flat facing down ~ pi/2.

import { useEffect, useRef } from "react";
import { Accelerometer } from "expo-sensors";

export function useTilt() {
  const tilt = useRef(0.26); // ~15 degrees down until the sensor reports
  useEffect(() => {
    Accelerometer.setUpdateInterval(100);
    const sub = Accelerometer.addListener(({ y, z }) => {
      tilt.current = Math.atan2(Math.abs(z), Math.abs(y));
    });
    return () => sub.remove();
  }, []);
  return tilt;
}
