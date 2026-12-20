/**
 * Pure, decoupled physics & cascade scheduling core for hyperrealistic
 * shockwave-driven destruction across all world entities in UMBRA.
 * Zero Three.js dependencies so every equation runs deterministically in node:test.
 */

export type DebrisShapeKind = 'block' | 'log' | 'plate' | 'foliage' | 'shard';

export type BuildingRuinArchetype =
  | 'cabin'
  | 'chapel'
  | 'gate'
  | 'tower'
  | 'masonry'
  | 'tent'
  | 'palisade'
  | 'stilt'
  | 'tombstone'
  | 'well'
  | 'bridge'
  | 'wagon'
  | 'stall'
  | 'lantern'
  | 'rock';

export type DestructionStage = 'intact' | 'shake' | 'strip' | 'tipping' | 'ruin';

export type TreeFailureMode = 'snap' | 'uproot' | 'scorch' | 'none';

export interface CascadeWaveSpec {
  originX: number;
  originZ: number;
  blastRadius: number;
  waveSpeed: number; // m/s (typical physical shock front: 28 - 46 m/s)
  tier: number;
  damageMult: number;
}

/** Computes realistic shockwave arrival delay in seconds from detonation origin. */
export function computeWaveArrivalDelay(
  distance: number,
  waveSpeed: number,
  minDelay = 0.0
): number {
  const safeSpeed = Math.max(8, waveSpeed);
  const d = Math.max(0, distance);
  return Math.max(minDelay, d / safeSpeed);
}

/**
 * Classifies how a tree fails based on normalized distance from epicenter,
 * species stiffness, blast tier, and soil moisture (0 = dry, 1 = swamp mud).
 */
export function selectTreeFailureMode(
  distRatio: number,
  species: 'pine' | 'oak' | 'dead',
  tier: number,
  moisture: number,
  rand01: number
): TreeFailureMode {
  if (distRatio > 1.28) return 'none';
  // Outer thermal perimeter: trees survive visibly scorched & shedding branches
  if (distRatio > 0.96) return 'scorch';

  // Inner core or saturated swamp soil favours dramatic rootball uprooting
  let uprootProb = 0.22 + Math.max(0, Math.min(1, moisture)) * 0.42;
  if (species === 'oak') uprootProb += 0.14;
  if (species === 'dead') uprootProb -= 0.22; // brittle dead wood snaps easily
  if (distRatio < 0.42) uprootProb += 0.22;
  if (tier >= 4) uprootProb += 0.12;

  return rand01 < Math.max(0.05, Math.min(0.88, uprootProb)) ? 'uproot' : 'snap';
}

/** Maps normalized cumulative damage [0..1] to progressive cascade stage. */
export function classifyDestructionStage(damage: number, hasTipped: boolean): DestructionStage {
  const d = Math.max(0, Math.min(1, damage));
  if (hasTipped && d >= 0.7) return 'ruin';
  if (d >= 0.7) return 'tipping';
  if (d >= 0.32) return 'strip';
  if (d >= 0.06) return 'shake';
  return 'intact';
}

/** Computes thermal scorch [0..1] applied to surviving perimeter trees/structures. */
export function computeThermalScorch(dist: number, blastRadius: number, tier: number): number {
  if (blastRadius <= 0 || dist >= blastRadius * 1.45) return 0;
  const u = Math.max(0, dist / (blastRadius * 1.45));
  const heatScale = Math.min(1.0, 0.58 + tier * 0.1);
  return Math.max(0, Math.min(1, Math.pow(1 - u, 1.6) * heatScale));
}

export interface TippingBodyState {
  angle: number; // radians tilted from upright (0 = vertical, PI/2 = flat on ground)
  angVel: number; // rad/s
  dirX: number; // unit horizontal fall direction X
  dirZ: number; // unit horizontal fall direction Z
  length: number; // center-of-mass lever arm length (meters)
  releaseAngle: number; // angle at which hinge snaps completely into free rigid-body
  released: boolean;
}

/**
 * Steps a hinged falling tree, wall panel, palisade log, or radio tower
 * using inverted-pendulum gravitational torque: alpha = (1.5 * g / L) * sin(theta).
 * Returns true on the exact tick when the hinge releases.
 */
export function stepTippingBody(state: TippingBodyState, dt: number, gravity = 14.5): boolean {
  if (state.released) return false;
  const safeLen = Math.max(0.8, state.length);
  const sinA = Math.sin(Math.max(0.05, state.angle));
  // Angular acceleration grows sharply as the tree/wall leans past vertical
  const alpha = (1.5 * gravity / safeLen) * sinA;
  state.angVel = Math.min(6.8, state.angVel + alpha * dt);
  state.angle += state.angVel * dt;

  if (state.angle >= state.releaseAngle) {
    state.angle = state.releaseAngle;
    state.released = true;
    return true;
  }
  return false;
}

export interface TypedDebrisState {
  shape: DebrisShapeKind;
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  avx: number;
  avy: number;
  avz: number;
  halfHeight: number;
  restitution: number;
  friction: number;
  drag: number;
  flutterPhase: number;
  settled: boolean;
  impactedOnce: boolean;
}

/** Shortest signed angle difference in [-PI, PI]. */
function shortestAngleDelta(from: number, to: number): number {
  let d = (to - from) % (Math.PI * 2);
  if (d > Math.PI) d -= Math.PI * 2;
  if (d < -Math.PI) d += Math.PI * 2;
  return d;
}

/**
 * Shape-aware ballistic rigid-body solver with:
 *  - Aerodynamic lift & wind flutter on flat plates, shingles, canvas & foliage
 *  - Horizontal slope alignment on long logs/timbers (never stuck upright!)
 *  - Heavy low-bounce settling for masonry & stone slabs
 *  - Automatic sleep (CPU cost 0 once settled)
 * Returns { bounced, impactSpeed } so caller triggers dust puffs & sparks.
 */
export function stepTypedDebrisBody(
  body: TypedDebrisState,
  dt: number,
  groundY: number,
  normalX: number,
  normalY: number,
  normalZ: number,
  windX: number,
  windZ: number,
  simTime: number
): { bounced: boolean; impactSpeed: number } {
  if (body.settled) return { bounced: false, impactSpeed: 0 };

  const gravity =
    body.shape === 'foliage'
      ? 5.2
      : body.shape === 'plate'
      ? 14.2
      : body.shape === 'shard'
      ? 17.5
      : 20.8;

  // Aerodynamic wind coupling & fluttering lift for light plates & botanical debris
  if (body.shape === 'foliage' || body.shape === 'plate') {
    const isLeaf = body.shape === 'foliage';
    const windMul = isLeaf ? 1.85 : 0.42;
    body.vx += (windX * windMul - body.vx * 0.25) * dt * (isLeaf ? 1.6 : 0.45);
    body.vz += (windZ * windMul - body.vz * 0.25) * dt * (isLeaf ? 1.6 : 0.45);
    // Lateral sinusoidal tumble / flutter lift
    const flutter = Math.sin(simTime * (isLeaf ? 6.5 : 4.2) + body.flutterPhase);
    body.vx += flutter * (isLeaf ? 2.4 : 0.85) * dt;
    body.vz += Math.cos(simTime * (isLeaf ? 5.3 : 3.6) + body.flutterPhase * 1.3) * (isLeaf ? 1.9 : 0.7) * dt;
    if (body.vy < 0) {
      // Lift slows terminal descent of broad leaves, bark strips, roof shingles, canvas
      const lift = isLeaf ? Math.min(3.8, -body.vy * 0.65) : Math.min(2.6, Math.abs(Math.sin(body.rx)) * -body.vy * 0.35);
      body.vy += lift * dt;
    }
  }

  const speed = Math.hypot(body.vx, body.vy, body.vz);
  const dragMul = Math.max(0, 1 - body.drag * (0.28 + speed * 0.032) * dt);
  body.vx *= dragMul;
  body.vz *= dragMul;
  body.vy = (body.vy - gravity * dt) * Math.max(0, 1 - body.drag * (body.shape === 'foliage' ? 0.55 : 0.14) * dt);

  body.px += body.vx * dt;
  body.py += body.vy * dt;
  body.pz += body.vz * dt;

  body.rx += body.avx * dt;
  body.ry += body.avy * dt;
  body.rz += body.avz * dt;

  const floorY = groundY + body.halfHeight;
  let bounced = false;
  let impactSpeed = 0;

  if (body.py <= floorY) {
    body.py = floorY;
    impactSpeed = Math.max(0, -body.vy);
    if (body.vy < (body.shape === 'foliage' ? -2.2 : -1.05)) {
      body.vy = -body.vy * body.restitution;
      bounced = true;
      body.impactedOnce = true;
      // Add subtle realistic tumble deflection from slope normal on bounce
      body.vx += normalX * impactSpeed * 0.22;
      body.vz += normalZ * impactSpeed * 0.22;
      body.avx *= 0.72;
      body.avz *= 0.72;
    } else {
      body.vy = 0;
    }

    const fMul = Math.max(0, 1 - body.friction * dt);
    body.vx *= fMul;
    body.vz *= fMul;

    // Shape-specific ground settling orientation (zero logs standing on end!)
    const ny = Math.max(0.25, normalY);
    const slopePitch = Math.atan2(normalZ, ny);
    const slopeRoll = -Math.atan2(normalX, ny);
    const alignRate = Math.min(1, dt * (body.shape === 'log' ? 9.5 : body.shape === 'plate' ? 8.5 : 4.2));

    if (body.shape === 'log' || body.shape === 'plate' || body.shape === 'foliage') {
      // Align flat to local slope normal while preserving yaw heading
      body.rx += shortestAngleDelta(body.rx, slopePitch) * alignRate;
      body.rz += shortestAngleDelta(body.rz, slopeRoll) * alignRate;
      body.avx *= Math.max(0, 1 - body.friction * 1.35 * dt);
      body.avy *= Math.max(0, 1 - body.friction * 1.2 * dt);
      body.avz *= Math.max(0, 1 - body.friction * 1.35 * dt);
    } else {
      body.avx *= Math.max(0, 1 - body.friction * 0.9 * dt);
      body.avy *= Math.max(0, 1 - body.friction * 0.95 * dt);
      body.avz *= Math.max(0, 1 - body.friction * 0.9 * dt);
    }

    if (
      Math.abs(body.vy) < 0.08 &&
      Math.hypot(body.vx, body.vz) < 0.16 &&
      Math.hypot(body.avx, body.avy, body.avz) < 0.28
    ) {
      if (body.shape === 'log' || body.shape === 'plate' || body.shape === 'foliage') {
        body.rx = slopePitch;
        body.rz = slopeRoll;
      }
      body.vx = 0;
      body.vy = 0;
      body.vz = 0;
      body.avx = 0;
      body.avy = 0;
      body.avz = 0;
      body.settled = true;
    }
  }

  return { bounced, impactSpeed };
}

export interface QueuedCascadeEvent<T = unknown> {
  fireAt: number;
  distance: number;
  kind: 'shake' | 'strip' | 'collapse' | 'tree' | 'rock' | 'prop' | 'lantern';
  damage: number;
  dirX: number;
  dirZ: number;
  tier: number;
  payload: T;
}

/**
 * Inserts a scheduled cascade event sorted ascending by `fireAt` so processing
 * the shockwave front is always strictly chronological without full-array sorts.
 */
export function enqueueCascadeEvent<T>(
  queue: QueuedCascadeEvent<T>[],
  event: QueuedCascadeEvent<T>
): void {
  let lo = 0;
  let hi = queue.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (queue[mid].fireAt <= event.fireAt) lo = mid + 1;
    else hi = mid;
  }
  queue.splice(lo, 0, event);
}

/**
 * Lightweight spatial height-stamp grid so falling rubble piles naturally
 * on top of settled debris mounds instead of flattening onto bare terrain.
 */
export class SpatialPileGrid {
  private readonly cellSize: number;
  private readonly maxStackHeight: number;
  private readonly heights = new Map<string, number>();

  constructor(cellSize = 0.72, maxStackHeight = 1.65) {
    this.cellSize = Math.max(0.25, cellSize);
    this.maxStackHeight = Math.max(0.2, maxStackHeight);
  }

  private key(gx: number, gz: number): string {
    return `${gx},${gz}`;
  }

  public sample(x: number, z: number): number {
    const gx = Math.floor(x / this.cellSize);
    const gz = Math.floor(z / this.cellSize);
    return this.heights.get(this.key(gx, gz)) ?? 0;
  }

  public stamp(x: number, z: number, radius: number, addHeight: number): void {
    if (addHeight <= 0) return;
    const gx0 = Math.floor((x - radius) / this.cellSize);
    const gx1 = Math.floor((x + radius) / this.cellSize);
    const gz0 = Math.floor((z - radius) / this.cellSize);
    const gz1 = Math.floor((z + radius) / this.cellSize);
    for (let gz = gz0; gz <= gz1; gz++) {
      const cz = (gz + 0.5) * this.cellSize;
      for (let gx = gx0; gx <= gx1; gx++) {
        const cx = (gx + 0.5) * this.cellSize;
        const d = Math.hypot(cx - x, cz - z);
        if (d > radius + this.cellSize * 0.5) continue;
        const falloff = Math.max(0.15, 1 - d / Math.max(0.25, radius + this.cellSize * 0.5));
        const k = this.key(gx, gz);
        const cur = this.heights.get(k) ?? 0;
        const next = Math.min(this.maxStackHeight, cur + addHeight * falloff);
        if (next > cur) this.heights.set(k, next);
      }
    }
  }

  public clear(): void {
    this.heights.clear();
  }
}

/**
 * Physical cooling curve [1..0] for glowing freshly-fractured charred edges.
 * Drops fast from incandescent orange to dull cherry red, then cools to matte charcoal.
 */
export function computeCharCoolFactor(ageSec: number, coolDurationSec = 32): number {
  if (ageSec <= 0) return 1;
  const dur = Math.max(1, coolDurationSec);
  if (ageSec >= dur) return 0;
  const t = ageSec / dur;
  return Math.max(0, Math.min(1, Math.pow(1 - t, 2.15)));
}

/**
 * Returns archetype-authentic glass shard hex color:
 * warm amber for oil lanterns, stained-glass jewel tones for chapel, cool greenish-clear for cabins.
 */
export function pickGlassTintHex(archetype: BuildingRuinArchetype, rand01: number): number {
  if (archetype === 'lantern') {
    return rand01 < 0.55 ? 0xf6b95d : 0xd98a36;
  }
  if (archetype === 'chapel') {
    if (rand01 < 0.28) return 0xb82832; // ruby stained glass
    if (rand01 < 0.56) return 0x2f5fa8; // cobalt
    if (rand01 < 0.80) return 0xdca43a; // amber gold
    return 0x2e7d57; // emerald
  }
  return rand01 < 0.5 ? 0xbdd6cf : 0xd8e5e8;
}

/**
 * Computes muted per-instance RGB tint variation so instanced rubble never looks clone-stamped
 * or blown-out like bright plastic toys.
 */
export function pickDebrisColorTint(
  kind: 'stone' | 'wood' | 'brick' | 'paper' | 'metal' | 'foliage',
  scorch01: number,
  rand01: number
): [number, number, number] {
  const s = Math.max(0, Math.min(1, scorch01));
  const shade = 0.62 + rand01 * 0.28;
  if (kind === 'stone') {
    const moss = rand01 > 0.72 ? 0.09 : 0;
    const cool = 0.96 + (rand01 - 0.5) * 0.08;
    const r = shade * (1 - s * 0.46) * (1 - moss * 0.42);
    const g = shade * (1 - s * 0.48) * (1 + moss * 0.28);
    const b = shade * (1 - s * 0.50) * cool * (1 - moss * 0.34);
    return [Math.max(0.16, Math.min(0.92, r)), Math.max(0.16, Math.min(0.92, g)), Math.max(0.16, Math.min(0.92, b))];
  }
  if (kind === 'brick') {
    // Muted soot-stained russet clay & weathered mortar balance (zero bright coral-red LEGO bricks)
    const red = 0.66 + rand01 * 0.18;
    const mul = 1 - s * 0.52;
    return [
      Math.max(0.18, Math.min(0.84, red * mul)),
      Math.max(0.14, Math.min(0.56, (0.42 + rand01 * 0.12) * mul)),
      Math.max(0.12, Math.min(0.48, (0.35 + rand01 * 0.10) * mul)),
    ];
  }
  if (kind === 'wood') {
    const char = 1 - s * 0.58;
    return [
      Math.max(0.14, Math.min(0.86, 0.84 * shade * char)),
      Math.max(0.13, Math.min(0.82, 0.78 * shade * char)),
      Math.max(0.11, Math.min(0.76, 0.70 * shade * char)),
    ];
  }
  if (kind === 'paper') {
    const yellow = 0.68 + rand01 * 0.14;
    const char = 1 - s * 0.48;
    return [yellow * char, (yellow - 0.06) * char, (yellow - 0.16) * char];
  }
  if (kind === 'metal') {
    const rust = rand01 > 0.48 ? 1 : 0;
    const mul = 1 - s * 0.32;
    return rust
      ? [0.76 * shade * mul, 0.50 * shade * mul, 0.38 * shade * mul]
      : [0.66 * shade * mul, 0.69 * shade * mul, 0.73 * shade * mul];
  }
  // foliage: dark boreal pine/olive/amber shift minus thermal scorch
  const autumn = rand01 > 0.78 ? 0.14 : 0;
  const char = 1 - s * 0.62;
  return [
    Math.max(0.12, (0.68 * shade + autumn) * char),
    Math.max(0.14, (0.78 * shade - autumn * 0.22) * char),
    Math.max(0.10, (0.58 * shade) * char),
  ];
}

/**
 * Generates irregular anisotropic per-instance 3D scaling so instanced rocks,
 * timbers, plates, splinters & glass never look like uniform scaled clones.
 */
export function computeAnisotropicDebrisScale(
  baseScale: number,
  shape: DebrisShapeKind,
  r1: number,
  r2: number,
  r3: number
): [number, number, number] {
  const s = Math.max(0.05, baseScale);
  const u1 = Math.max(0, Math.min(1, r1));
  const u2 = Math.max(0, Math.min(1, r2));
  const u3 = Math.max(0, Math.min(1, r3));
  if (shape === 'log') {
    return [s * (0.78 + u1 * 0.52), s * (0.78 + u2 * 0.42), s * (0.78 + u3 * 0.42)];
  }
  if (shape === 'plate') {
    return [s * (0.74 + u1 * 0.58), s * (0.75 + u2 * 0.55), s * (0.72 + u3 * 0.56)];
  }
  if (shape === 'shard') {
    return [s * (0.55 + u1 * 0.95), s * (0.60 + u2 * 0.85), s * (0.8 + u3 * 0.45)];
  }
  if (shape === 'foliage') {
    return [s * (0.78 + u1 * 0.46), s * (0.8 + u2 * 0.42), s * (0.76 + u3 * 0.48)];
  }
  // block: wide slab vs tall wedge vs chunky boulder
  return [s * (0.72 + u1 * 0.62), s * (0.58 + u2 * 0.68), s * (0.72 + u3 * 0.58)];
}

/**
 * Smooth end-of-life crumbling & ground-burial transform for settling/expiring debris.
 * Over the final `fadeFrac` of life, the piece settles downward into soil/ash while
 * flaking/flattening vertically instead of popping instantly out of existence.
 */
export function computeDebrisCrumbleTransform(
  age: number,
  maxAge: number,
  baseSx: number,
  baseSy: number,
  baseSz: number,
  halfHeight: number,
  fadeFrac = 0.14
): { sx: number; sy: number; sz: number; sinkY: number; fade01: number } {
  if (maxAge <= 0) return { sx: 0, sy: 0, sz: 0, sinkY: halfHeight * 1.4, fade01: 1 };
  const start = maxAge * (1 - Math.max(0.02, Math.min(0.45, fadeFrac)));
  if (age <= start) {
    return { sx: baseSx, sy: baseSy, sz: baseSz, sinkY: 0, fade01: 0 };
  }
  const t = Math.max(0, Math.min(1, (age - start) / Math.max(0.001, maxAge - start)));
  const ease = t * t * (3 - 2 * t);
  const lateralKeep = 1 - Math.pow(ease, 1.5) * 0.72;
  const verticalKeep = 1 - ease * 0.94;
  return {
    sx: baseSx * lateralKeep,
    sy: baseSy * verticalKeep,
    sz: baseSz * lateralKeep,
    sinkY: ease * Math.max(0.08, halfHeight * 1.45),
    fade01: ease,
  };
}

/**
 * Determines whether a heavy debris body fractures into smaller secondary shards
 * upon slamming into the terrain (capped to once per instance to prevent recursion).
 */
export function shouldShatterOnImpact(
  shape: DebrisShapeKind,
  impactSpeed: number,
  alreadyShattered: boolean,
  isMicroPool: boolean
): boolean {
  if (alreadyShattered || isMicroPool) return false;
  if (shape === 'block') return impactSpeed >= 4.2;
  if (shape === 'log') return impactSpeed >= 4.6;
  if (shape === 'plate') return impactSpeed >= 5.2;
  if (shape === 'shard') return impactSpeed >= 2.8;
  return false;
}

/**
 * Exact continuous world center + heading for releasing a hinged tipping tree/panel
 * into its horizontal resting mesh with zero position jump.
 */
export function computeContinuousTrunkReleasePose(
  baseX: number,
  baseY: number,
  baseZ: number,
  dirX: number,
  dirZ: number,
  angle: number,
  halfLength: number
): { px: number; py: number; pz: number; yaw: number } {
  const horiz = Math.sin(angle) * halfLength;
  const vert = Math.cos(angle) * halfLength;
  const norm = Math.hypot(dirX, dirZ) || 1;
  const dx = dirX / norm;
  const dz = dirZ / norm;
  return {
    px: baseX + dx * horiz,
    py: baseY + vert,
    pz: baseZ + dz * horiz,
    // Local +X oriented logs point along (cos(yaw), 0, -sin(yaw))
    yaw: Math.atan2(-dz, dx),
  };
}

