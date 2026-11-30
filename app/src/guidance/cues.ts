// Turns a Scene into a spoken cue, and smooths cues over time.

import { Scene, Col } from "./scene";
import { WARN_M } from "./geometry";

export type Cue = "clear ahead" | "veer left" | "veer right" | "obstacle ahead" | "caution";

const MIN_WALK = 0.35;     // a column needs at least this much walkable ground to count as clear
const NO_PATH_WALK = 0.15; // below this everywhere = no path visible

export function decideCue(s: Scene): Cue {
  if (Math.max(s.walk.left, s.walk.center, s.walk.right) < NO_PATH_WALK) return "caution";

  const ok = (c: Col) => s.near[c] > WARN_M && s.walk[c] >= MIN_WALK;
  if (ok("center")) return "clear ahead";

  const l = ok("left");
  const r = ok("right");
  if (l && r) return s.near.left >= s.near.right ? "veer left" : "veer right";
  if (l) return "veer left";
  if (r) return "veer right";
  return "obstacle ahead";
}

// Only change the spoken cue when most recent frames agree; don't repeat too often.
export class CueSmoother {
  private history: Cue[] = [];
  private lastSpoken: Cue | null = null;
  private lastTime = 0;

  constructor(private window = 5, private cooldownMs = 1500, private repeatMs = 4000) {}

  update(raw: Cue, now: number): { stable: Cue; speak: Cue | null } {
    this.history.push(raw);
    if (this.history.length > this.window) this.history.shift();

    // majority vote over the recent history
    const counts = new Map<Cue, number>();
    for (const c of this.history) counts.set(c, (counts.get(c) ?? 0) + 1);
    let stable = raw;
    let best = 0;
    counts.forEach((n, c) => {
      if (n > best) {
        best = n;
        stable = c;
      }
    });

    const since = now - this.lastTime;
    const changed = stable !== this.lastSpoken && since >= this.cooldownMs;
    const repeatWarning = stable !== "clear ahead" && since >= this.repeatMs;
    if (changed || repeatWarning) {
      this.lastSpoken = stable;
      this.lastTime = now;
      return { stable, speak: stable };
    }
    return { stable, speak: null };
  }
}
