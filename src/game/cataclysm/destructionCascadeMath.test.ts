import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SpatialPileGrid,
  classifyDestructionStage,
  computeAnisotropicDebrisScale,
  computeCharCoolFactor,
  computeContinuousTrunkReleasePose,
  computeDebrisCrumbleTransform,
  computeThermalScorch,
  computeWaveArrivalDelay,
  enqueueCascadeEvent,
  pickDebrisColorTint,
  pickGlassTintHex,
  selectTreeFailureMode,
  shouldShatterOnImpact,
  stepTippingBody,
  stepTypedDebrisBody,
  type QueuedCascadeEvent,
  type TippingBodyState,
  type TypedDebrisState,
} from './destructionCascadeMath';

test('shockwave arrival delay increases linearly with distance', () => {
  assert.equal(computeWaveArrivalDelay(0, 36), 0);
  const t1 = computeWaveArrivalDelay(18, 36);
  const t2 = computeWaveArrivalDelay(36, 36);
  assert.ok(Math.abs(t1 - 0.5) < 1e-6);
  assert.ok(Math.abs(t2 - 1.0) < 1e-6);
  assert.equal(computeWaveArrivalDelay(10, 0), 10 / 8); // clamps min speed
});

test('tree failure mode differentiates snap, uproot, thermal scorch, and untouched', () => {
  assert.equal(selectTreeFailureMode(1.5, 'pine', 3, 0.2, 0.1), 'none');
  assert.equal(selectTreeFailureMode(1.1, 'pine', 3, 0.2, 0.1), 'scorch');
  // Close swamp oak with low roll uproots
  assert.equal(selectTreeFailureMode(0.25, 'oak', 4, 0.9, 0.2), 'uproot');
  // Brittle dead tree far out with high roll snaps
  assert.equal(selectTreeFailureMode(0.85, 'dead', 1, 0.0, 0.9), 'snap');
});

test('building destruction stage progresses monotonically from intact to ruin', () => {
  assert.equal(classifyDestructionStage(0, false), 'intact');
  assert.equal(classifyDestructionStage(0.15, false), 'shake');
  assert.equal(classifyDestructionStage(0.45, false), 'strip');
  assert.equal(classifyDestructionStage(0.82, false), 'tipping');
  assert.equal(classifyDestructionStage(0.82, true), 'ruin');
});

test('thermal scorch fades smoothly outward from epicenter', () => {
  const s0 = computeThermalScorch(0, 20, 4);
  const s1 = computeThermalScorch(15, 20, 4);
  const s2 = computeThermalScorch(40, 20, 4);
  assert.ok(s0 > s1 && s1 > 0);
  assert.equal(s2, 0);
});

test('hinged tipping solver accelerates under gravity and releases cleanly', () => {
  const tip: TippingBodyState = {
    angle: 0.12,
    angVel: 0.85,
    dirX: 1,
    dirZ: 0,
    length: 5.5,
    releaseAngle: 1.38,
    released: false,
  };
  let releasedAt = -1;
  let prevVel = tip.angVel;
  for (let i = 0; i < 200; i++) {
    const didRelease = stepTippingBody(tip, 0.02);
    assert.ok(tip.angVel >= prevVel, 'angular velocity must accelerate during gravity tip');
    prevVel = tip.angVel;
    if (didRelease) {
      releasedAt = i;
      break;
    }
  }
  assert.ok(releasedAt > 0 && releasedAt < 150, `expected natural release frame, got ${releasedAt}`);
  assert.equal(tip.released, true);
  assert.equal(tip.angle, tip.releaseAngle);
});

test('typed debris solver aligns fallen logs horizontally on slopes and sleeps cleanly', () => {
  const log: TypedDebrisState = {
    shape: 'log',
    px: 0,
    py: 2.5,
    pz: 0,
    vx: 4,
    vy: 2,
    vz: 0,
    rx: 1.2,
    ry: 0.5,
    rz: -0.9,
    avx: 2.2,
    avy: 0.4,
    avz: -1.8,
    halfHeight: 0.22,
    restitution: 0.16,
    friction: 5.2,
    drag: 0.18,
    flutterPhase: 0.5,
    settled: false,
    impactedOnce: false,
  };
  const slopeNx = 0.2;
  const slopeNy = 0.96;
  const slopeNz = 0.15;
  for (let i = 0; i < 700; i++) {
    stepTypedDebrisBody(log, 0.02, 0, slopeNx, slopeNy, slopeNz, 0, 0, i * 0.02);
    if (log.settled) break;
  }
  assert.equal(log.settled, true);
  assert.ok(Math.abs(log.rx - Math.atan2(slopeNz, slopeNy)) < 0.05);
  assert.ok(Math.abs(log.rz - -Math.atan2(slopeNx, slopeNy)) < 0.05);
});

test('foliage debris drifts with wind and falls far slower than stone blocks', () => {
  const leaf: TypedDebrisState = {
    shape: 'foliage',
    px: 0, py: 10, pz: 0,
    vx: 0, vy: 0, vz: 0,
    rx: 0, ry: 0, rz: 0,
    avx: 1, avy: 2, avz: 1,
    halfHeight: 0.06, restitution: 0.05, friction: 6, drag: 0.9,
    flutterPhase: 0, settled: false, impactedOnce: false,
  };
  const block: TypedDebrisState = {
    shape: 'block',
    px: 0, py: 10, pz: 0,
    vx: 0, vy: 0, vz: 0,
    rx: 0, ry: 0, rz: 0,
    avx: 1, avy: 2, avz: 1,
    halfHeight: 0.25, restitution: 0.18, friction: 5.5, drag: 0.14,
    flutterPhase: 0, settled: false, impactedOnce: false,
  };
  for (let i = 0; i < 30; i++) {
    stepTypedDebrisBody(leaf, 0.02, 0, 0, 1, 0, 6.0, 0, i * 0.02);
    stepTypedDebrisBody(block, 0.02, 0, 0, 1, 0, 6.0, 0, i * 0.02);
  }
  assert.ok(leaf.py > block.py + 1.5, 'foliage must fall slower than stone');
  assert.ok(leaf.px > 1.5, 'foliage must drift noticeably in wind');
});

test('cascade queue preserves strict chronological order', () => {
  const q: QueuedCascadeEvent<string>[] = [];
  const make = (fireAt: number, id: string): QueuedCascadeEvent<string> => ({
    fireAt, distance: fireAt * 30, kind: 'prop', damage: 0.5, dirX: 1, dirZ: 0, tier: 2, payload: id,
  });
  enqueueCascadeEvent(q, make(0.8, 'late'));
  enqueueCascadeEvent(q, make(0.1, 'first'));
  enqueueCascadeEvent(q, make(0.45, 'mid'));
  enqueueCascadeEvent(q, make(0.45, 'mid2'));
  assert.deepEqual(q.map((e) => e.payload), ['first', 'mid', 'mid2', 'late']);
});

test('SpatialPileGrid stacks rubble heights smoothly, caps max height, and resets cleanly', () => {
  const grid = new SpatialPileGrid(0.7, 1.2);
  assert.equal(grid.sample(2, 3), 0);
  grid.stamp(2, 3, 0.9, 0.4);
  const h1 = grid.sample(2, 3);
  assert.ok(h1 > 0.25 && h1 <= 0.4);
  for (let i = 0; i < 8; i++) grid.stamp(2, 3, 0.9, 0.4);
  assert.equal(grid.sample(2, 3), 1.2);
  assert.equal(grid.sample(10, 10), 0);
  grid.clear();
  assert.equal(grid.sample(2, 3), 0);
});

test('char cooling curve decays monotonically from 1 to 0', () => {
  assert.equal(computeCharCoolFactor(0, 30), 1);
  const cMid = computeCharCoolFactor(15, 30);
  assert.ok(cMid > 0.1 && cMid < 0.4);
  assert.equal(computeCharCoolFactor(35, 30), 0);
});

test('archetype glass tinting distinguishes lanterns, stained-glass chapel, and cabins', () => {
  assert.equal(pickGlassTintHex('lantern', 0.2), 0xf6b95d);
  assert.notEqual(pickGlassTintHex('chapel', 0.1), pickGlassTintHex('chapel', 0.4));
  assert.equal(pickGlassTintHex('cabin', 0.1), 0xbdd6cf);
});

test('debris color tinting darkens cleanly under thermal scorch', () => {
  const clean = pickDebrisColorTint('wood', 0, 0.6);
  const charred = pickDebrisColorTint('wood', 0.95, 0.6);
  assert.ok(charred[0] < clean[0] && charred[1] < clean[1] && charred[2] < clean[2]);
});

test('continuous trunk release pose aligns log center and heading exactly with tipping angle', () => {
  const pose = computeContinuousTrunkReleasePose(10, 1, 20, 0, -1, Math.PI / 2, 3.5);
  assert.ok(Math.abs(pose.px - 10) < 1e-5);
  assert.ok(Math.abs(pose.pz - 16.5) < 1e-5);
  assert.ok(Math.abs(pose.py - 1) < 1e-5);
  // Local +X rotated by PI/2 around Y points to -Z
  assert.ok(Math.abs(pose.yaw - Math.PI / 2) < 1e-5);
});

test('anisotropic debris scale breaks uniform cloning and stays positive across shapes', () => {
  const [sx, sy, sz] = computeAnisotropicDebrisScale(1.2, 'block', 0.9, 0.1, 0.5);
  assert.ok(sx > sy && sy > 0 && sz > 0);
  const [lx, ly, lz] = computeAnisotropicDebrisScale(1.0, 'log', 1.0, 0.2, 0.2);
  assert.ok(lx > ly && lx > lz);
});

test('crumble-and-sink transform holds steady until final fade window then sinks and flattens smoothly', () => {
  const intact = computeDebrisCrumbleTransform(50, 100, 1.0, 0.8, 1.1, 0.3, 0.14);
  assert.equal(intact.fade01, 0);
  assert.equal(intact.sinkY, 0);
  assert.equal(intact.sx, 1.0);

  const mid = computeDebrisCrumbleTransform(93, 100, 1.0, 0.8, 1.1, 0.3, 0.14);
  assert.ok(mid.fade01 > 0.3 && mid.fade01 < 0.7);
  assert.ok(mid.sy < 0.8 && mid.sinkY > 0.05);

  const end = computeDebrisCrumbleTransform(100, 100, 1.0, 0.8, 1.1, 0.3, 0.14);
  assert.equal(end.fade01, 1);
  assert.ok(end.sy < 0.06 && end.sinkY > 0.35);
});

test('secondary impact shattering triggers only once on heavy high-speed impacts', () => {
  assert.equal(shouldShatterOnImpact('block', 5.0, false, false), true);
  assert.equal(shouldShatterOnImpact('block', 5.0, true, false), false);
  assert.equal(shouldShatterOnImpact('block', 5.0, false, true), false);
  assert.equal(shouldShatterOnImpact('block', 2.0, false, false), false);
  assert.equal(shouldShatterOnImpact('foliage', 12.0, false, false), false);
  assert.equal(shouldShatterOnImpact('log', 5.2, false, false), true);
  assert.equal(shouldShatterOnImpact('shard', 3.4, false, false), true);
});

test('muted Nordic debris color tints never blow out above realistic luminance', () => {
  for (const kind of ['stone', 'wood', 'brick', 'metal', 'foliage'] as const) {
    const [r, g, b] = pickDebrisColorTint(kind, 0, 1.0);
    assert.ok(r <= 0.92 && g <= 0.92 && b <= 0.92, `${kind} tint too bright: ${r},${g},${b}`);
  }
});
