/**
 * Ultra-Detailed Multi-Scale Fractured PBR Debris & Articulated Ruin Library.
 * - Fixed maximum visual fidelity on BOTH desktop and mobile (zero downscaling).
 * - High-definition 512px stone & wood PBR triplets + dedicated wet peat soil PBR
 *   + woven frayed canvas cloth PBR + procedural contact/scorch/sawdust/root-pit decals.
 * - Dual-face fracture encoding via vertex colors:
 *     weathered/mossy/soot exterior  vs.  fresh pale cleaved interior
 *     (fibrous heartwood, pale granular granite/mortar, bright sheared steel).
 * - Real stepped radial splinter prism stumps, organic dirt-and-root rootballs,
 *   micro-gravel chips, razor wood splinters, bonded brick clusters, interior props,
 *   and articulated ruin shells with protruding ashlar stones, exposed timber framing,
 *   and bent iron rebar sticking out of fractured rims.
 */

import * as THREE from 'three';
import type { BuildingRuinArchetype } from './destructionCascadeMath';

function hash3(x: number, y: number, z: number, seed: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7 + seed * 19.19) * 43758.5453;
  return n - Math.floor(n);
}

function makeRng(seed: number): () => number {
  let s = (Math.floor(Math.abs(seed) * 9973) >>> 0) || 1;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Converts indexed geometry to non-indexed (disposing source) and passes through already non-indexed geometry without warning. */
function takeNonIndexed(src: THREE.BufferGeometry): THREE.BufferGeometry {
  if (!src.index) return src;
  const out = src.toNonIndexed();
  src.dispose();
  return out;
}

/** Projects world-density box UVs using dominant vertex normal axis. */
function applyBoxUvs(geo: THREE.BufferGeometry, uvScale = 1.6): void {
  const pos = geo.attributes.position;
  const norm = geo.attributes.normal;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const ax = norm ? Math.abs(norm.getX(i)) : 0;
    const ay = norm ? Math.abs(norm.getY(i)) : 1;
    const az = norm ? Math.abs(norm.getZ(i)) : 0;
    if (ay >= ax && ay >= az) {
      uv[i * 2] = x * uvScale;
      uv[i * 2 + 1] = z * uvScale;
    } else if (ax >= az) {
      uv[i * 2] = z * uvScale;
      uv[i * 2 + 1] = y * uvScale;
    } else {
      uv[i * 2] = x * uvScale;
      uv[i * 2 + 1] = y * uvScale;
    }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

function paintColors(
  geo: THREE.BufferGeometry,
  fn: (x: number, y: number, z: number, nx: number, ny: number, nz: number) => [number, number, number]
): void {
  const pos = geo.attributes.position;
  const norm = geo.attributes.normal;
  const col = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const [r, g, b] = fn(
      pos.getX(i),
      pos.getY(i),
      pos.getZ(i),
      norm ? norm.getX(i) : 0,
      norm ? norm.getY(i) : 1,
      norm ? norm.getZ(i) : 0
    );
    col[i * 3] = clamp01(r);
    col[i * 3 + 1] = clamp01(g);
    col[i * 3 + 2] = clamp01(b);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
}

/** Builds a real tangent-space Sobel normalMap DataTexture (linear) from a height field [0..1]. */
function heightToNormalTexture(heights: Float32Array, size: number, strength = 2.8): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const at = (x: number, y: number): number => {
    const wx = ((x % size) + size) % size;
    const wy = ((y % size) + size) % size;
    return heights[wy * size + wx];
  };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tl = at(x - 1, y - 1);
      const t = at(x, y - 1);
      const tr = at(x + 1, y - 1);
      const l = at(x - 1, y);
      const r = at(x + 1, y);
      const bl = at(x - 1, y + 1);
      const b = at(x, y + 1);
      const br = at(x + 1, y + 1);
      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);
      const idx = (y * size + x) * 4;
      data[idx] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      data[idx + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      data[idx + 2] = Math.round(((dz * invLen) * 0.5 + 0.5) * 255);
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/** Merges multiple compatible BufferGeometries (position, normal, uv, color). */
function mergeSimpleGeos(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let vTotal = 0;
  let iTotal = 0;
  for (const g of geos) {
    vTotal += g.attributes.position.count;
    iTotal += g.index ? g.index.count : g.attributes.position.count;
  }
  const pos = new Float32Array(vTotal * 3);
  const norm = new Float32Array(vTotal * 3);
  const uv = new Float32Array(vTotal * 2);
  const col = new Float32Array(vTotal * 3);
  const idx = new Uint32Array(iTotal);

  let vOff = 0;
  let iOff = 0;
  for (const g of geos) {
    if (!g.attributes.normal) g.computeVertexNormals();
    const p = g.attributes.position;
    const n = g.attributes.normal;
    const u = g.attributes.uv;
    const c = g.attributes.color;
    for (let i = 0; i < p.count; i++) {
      const o3 = (vOff + i) * 3;
      const o2 = (vOff + i) * 2;
      pos[o3] = p.getX(i);
      pos[o3 + 1] = p.getY(i);
      pos[o3 + 2] = p.getZ(i);
      norm[o3] = n ? n.getX(i) : 0;
      norm[o3 + 1] = n ? n.getY(i) : 1;
      norm[o3 + 2] = n ? n.getZ(i) : 0;
      uv[o2] = u ? u.getX(i) : 0;
      uv[o2 + 1] = u ? u.getY(i) : 0;
      col[o3] = c ? c.getX(i) : 1;
      col[o3 + 1] = c ? c.getY(i) : 1;
      col[o3 + 2] = c ? c.getZ(i) : 1;
    }
    if (g.index) {
      const gi = g.index;
      for (let i = 0; i < gi.count; i++) idx[iOff + i] = gi.getX(i) + vOff;
      iOff += gi.count;
    } else {
      for (let i = 0; i < p.count; i++) idx[iOff + i] = vOff + i;
      iOff += p.count;
    }
    vOff += p.count;
    g.dispose();
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  out.setAttribute('color', new THREE.BufferAttribute(col, 3));
  out.setIndex(new THREE.BufferAttribute(idx, 1));
  return out;
}

export interface PbrTextureTriplet {
  map: THREE.CanvasTexture;
  normalMap: THREE.DataTexture;
  roughnessMap: THREE.DataTexture;
}

/**
 * Seamless tileable periodic value helper for natural mineral strata & organic grain
 * (zero rectangular brick wallpaper or harsh repeating grid lines).
 */
function tileNoise(u: number, v: number, freq: number, seed: number): number {
  const a = u * Math.PI * 2 * freq;
  const b = v * Math.PI * 2 * freq;
  const s1 = Math.sin(a + Math.cos(b * 1.0 + seed * 1.7) * 0.85 + seed);
  const s2 = Math.cos(b * 1.0 - Math.sin(a * 1.0 - seed * 2.3) * 0.75 + seed * 0.5);
  const s3 = Math.sin((a + b) * 1.0 + seed * 3.1) * 0.5;
  return (s1 * 0.4 + s2 * 0.4 + s3 * 0.4) * 0.5 + 0.5;
}

/** High-definition 512px procedural PBR triplet for natural fractured Nordic granite, slate, quartz & damp moss. */
export function createFracturedStonePbr(size = 512): PbrTextureTriplet {
  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const ctx = cCanvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const heights = new Float32Array(size * size);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Domain warp so strata & fissures fracture organically with zero geometric wallpaper grid
      const wx = u + (tileNoise(u, v, 2, 1.3) - 0.5) * 0.14 + (tileNoise(u, v, 5, 4.7) - 0.5) * 0.05;
      const wy = v + (tileNoise(u, v, 2, 8.1) - 0.5) * 0.14 + (tileNoise(u, v, 5, 3.2) - 0.5) * 0.05;

      const macro = tileNoise(wx, wy, 2, 11.4);
      const strata = tileNoise(wx * 1.0, wy * 2.0, 3, 23.7);
      const medium = tileNoise(wx, wy, 7, 37.9);
      const fine = hash3(x * 0.48, y * 0.48, 3, 29) * 0.55 + hash3(x * 0.18, y * 0.18, 4, 53) * 0.45;
      const microPore = hash3(x * 0.91, y * 0.91, 5, 79);

      // Irregular ridged fracture fissures (sharp thin dark cleavage cracks)
      const r1 = Math.abs(tileNoise(wx, wy, 3, 41.2) * 2.0 - 1.0);
      const r2 = Math.abs(tileNoise(wx + 0.37, wy + 0.19, 6, 67.5) * 2.0 - 1.0);
      const fissure = r1 < 0.052 ? 1.0 - r1 / 0.052 : 0.0;
      const microCrack = r2 < 0.044 ? (1.0 - r2 / 0.044) * 0.72 : 0.0;
      const crackAmt = Math.max(fissure, microCrack);

      // Subtle crystalline quartz/mica flecks & damp olive-charcoal lichen pockets
      const quartz = microPore > 0.935 && crackAmt < 0.15 ? (microPore - 0.935) / 0.065 : 0.0;
      const mica = microPore < 0.055 && crackAmt < 0.15 ? 1.0 : 0.0;
      const mossMask = clamp01((macro * 0.55 + medium * 0.45 - 0.66) * 4.5) * (crackAmt < 0.3 ? 1.0 : 0.3);
      const rustStain = clamp01((tileNoise(wx, wy, 3, 91.3) - 0.68) * 3.8);

      const h =
        0.54 +
        (strata - 0.5) * 0.24 +
        (medium - 0.5) * 0.20 +
        (fine - 0.5) * 0.14 -
        crackAmt * 0.48 -
        (microPore > 0.89 ? 0.09 : 0) +
        quartz * 0.08;
      heights[y * size + x] = clamp01(h);

      // Neutral cool-charcoal Nordic granite base (no loud white mortar lines or bright cream blocks)
      const soot = 0.72 + 0.28 * tileNoise(u, v, 1, 59.1);
      let lum = (106 + (strata - 0.5) * 38 + (medium - 0.5) * 34 + (fine - 0.5) * 28) * soot;
      let r = lum * 0.99;
      let g = lum * 0.99;
      let b = lum * 0.96;

      if (rustStain > 0.01) {
        r += rustStain * 24;
        g += rustStain * 10;
        b -= rustStain * 8;
      }
      if (mossMask > 0.01) {
        const mr = 58 + fine * 28;
        const mg = 68 + fine * 34;
        const mb = 48 + fine * 20;
        const k = mossMask * 0.68;
        r = r + (mr - r) * k;
        g = g + (mg - g) * k;
        b = b + (mb - b) * k;
      }
      if (quartz > 0.01) {
        const qAdd = quartz * 54;
        r += qAdd; g += qAdd; b += qAdd * 0.96;
      } else if (mica > 0.01) {
        r *= 0.58; g *= 0.58; b *= 0.62;
      }
      if (crackAmt > 0.01) {
        const k = crackAmt * 0.82;
        r = r * (1 - k) + 22 * k;
        g = g * (1 - k) + 21 * k;
        b = b * (1 - k) + 20 * k;
      }

      const idx = (y * size + x) * 4;
      img.data[idx] = Math.min(255, Math.max(0, r));
      img.data[idx + 1] = Math.min(255, Math.max(0, g));
      img.data[idx + 2] = Math.min(255, Math.max(0, b));
      img.data[idx + 3] = 255;

      // Specular dark mica & quartz vs matte dusty fracture planes & moss
      const baseRough = crackAmt > 0.25 ? 0.96 : mossMask > 0.35 ? 0.94 : quartz > 0.2 ? 0.52 : mica > 0.5 ? 0.44 : 0.78 + (1 - fine) * 0.16;
      const rv = Math.round(clamp01(baseRough) * 255);
      rough[idx] = rv;
      rough[idx + 1] = rv;
      rough[idx + 2] = rv;
      rough[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cCanvas);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const normalMap = heightToNormalTexture(heights, size, 4.6);
  const roughnessMap = new THREE.DataTexture(rough, size, size, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.needsUpdate = true;
  return { map, normalMap, roughnessMap };
}

/** High-definition 512px procedural PBR triplet for domain-warped Nordic bark plates & split wood fibers. */
export function createDualWoodPbr(size = 512): PbrTextureTriplet {
  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const ctx = cCanvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const heights = new Float32Array(size * size);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Organic low-frequency knot-whorl warping along longitudinal wood fibers
      const whorl = (tileNoise(u, v, 2, 19.3) - 0.5) * 0.14 + (tileNoise(u, v, 4, 43.1) - 0.5) * 0.045;
      const wu = u + whorl;
      const fiberA = tileNoise(wu * 3.0, v * 0.5, 4, 13.7);
      const fiberB = tileNoise(wu * 6.0, v * 1.0, 5, 27.3);
      const micro = hash3(x * 0.62, y * 0.11, 3, 73);
      const weather = tileNoise(u, v, 3, 71.9);

      // Deep irregular longitudinal bark fissures (no straight repeating horizontal stripes)
      const fissureNoise = Math.abs(tileNoise(wu * 2.0, v * 0.5, 5, 83.4) * 2.0 - 1.0);
      const fissure = fissureNoise < 0.095 ? 1.0 - fissureNoise / 0.095 : 0.0;
      const checkNoise = Math.abs(tileNoise(wu * 1.0, v * 2.0, 6, 51.2) * 2.0 - 1.0);
      const crossCheck = checkNoise < 0.042 ? (1.0 - checkNoise / 0.042) * 0.55 : 0.0;
      const furrow = Math.max(fissure, crossCheck);

      const h = 0.28 + fiberA * 0.34 + fiberB * 0.22 + micro * 0.16 - furrow * 0.48;
      heights[y * size + x] = clamp01(h);

      // Muted ash-brown/umber Nordic wood so vertex colors control bark vs pale split heartwood naturally
      const lum = (102 + fiberA * 46 + fiberB * 28 + micro * 18) * (0.76 + weather * 0.24) * (1.0 - furrow * 0.56);
      const idx = (y * size + x) * 4;
      img.data[idx] = Math.min(255, lum * 1.05);
      img.data[idx + 1] = Math.min(255, lum * 0.96);
      img.data[idx + 2] = Math.min(255, lum * 0.85);
      img.data[idx + 3] = 255;

      const rv = Math.round(clamp01(0.76 + (1 - fiberA) * 0.16 + furrow * 0.12) * 255);
      rough[idx] = rv;
      rough[idx + 1] = rv;
      rough[idx + 2] = rv;
      rough[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cCanvas);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const normalMap = heightToNormalTexture(heights, size, 4.2);
  const roughnessMap = new THREE.DataTexture(rough, size, size, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.needsUpdate = true;
  return { map, normalMap, roughnessMap };
}

/** Dedicated wet peat soil + embedded pale gravel pebbles PBR triplet for uprooted rootballs! */
export function createWetSoilPbr(size = 256): PbrTextureTriplet {
  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const ctx = cCanvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const heights = new Float32Array(size * size);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const clump = hash3(x * 0.08, y * 0.08, 1, 31) * 0.55 + hash3(x * 0.24, y * 0.24, 2, 57) * 0.45;
      const grit = hash3(x * 0.72, y * 0.72, 3, 91);
      const isPebble = grit > 0.945;
      const isRootFiber = Math.abs(Math.sin(x * 0.14 + y * 0.09 + clump * 5.0)) < 0.032;

      const h = isPebble ? 0.88 : isRootFiber ? 0.66 : 0.22 + clump * 0.54;
      heights[y * size + x] = clamp01(h);

      let r: number, g: number, b: number, rv: number;
      if (isPebble) {
        r = 128; g = 122; b = 112; rv = 195;
      } else if (isRootFiber) {
        r = 104; g = 74; b = 46; rv = 220;
      } else {
        const lum = 34 + clump * 46;
        r = lum * 1.18; g = lum * 0.86; b = lum * 0.62;
        rv = Math.round(clamp01(0.42 + clump * 0.36) * 255); // glossy wet clumped mud
      }
      const idx = (y * size + x) * 4;
      img.data[idx] = Math.min(255, r);
      img.data[idx + 1] = Math.min(255, g);
      img.data[idx + 2] = Math.min(255, b);
      img.data[idx + 3] = 255;
      rough[idx] = rv;
      rough[idx + 1] = rv;
      rough[idx + 2] = rv;
      rough[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cCanvas);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  const normalMap = heightToNormalTexture(heights, size, 4.0);
  const roughnessMap = new THREE.DataTexture(rough, size, size, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.needsUpdate = true;
  return { map, normalMap, roughnessMap };
}

/** Woven canvas cloth PBR triplet with frayed torn edges & soot staining. */
export function createWeaveClothPbr(size = 256): PbrTextureTriplet {
  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const ctx = cCanvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const heights = new Float32Array(size * size);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const warp = Math.sin(x * 1.45) * 0.5 + 0.5;
      const weft = Math.sin(y * 1.45) * 0.5 + 0.5;
      const weave = ((x + y) % 2 === 0 ? warp : weft) * 0.55 + 0.45;
      const stain = hash3(x * 0.035, y * 0.035, 1, 83);
      const u = x / size - 0.5;
      const v = y / size - 0.5;
      const distEdge = Math.max(Math.abs(u), Math.abs(v)) * 2;
      const fray = distEdge + (hash3(x * 0.25, y * 0.25, 2, 19) - 0.5) * 0.26;
      const alpha = fray > 0.94 ? 0 : 255;

      heights[y * size + x] = weave;
      const lum = (138 + weave * 54) * (0.58 + stain * 0.42);
      const idx = (y * size + x) * 4;
      img.data[idx] = Math.min(255, lum * 1.04);
      img.data[idx + 1] = Math.min(255, lum * 0.94);
      img.data[idx + 2] = Math.min(255, lum * 0.78);
      img.data[idx + 3] = alpha;
      const rv = Math.round(clamp01(0.86 + (1 - weave) * 0.14) * 255);
      rough[idx] = rv; rough[idx + 1] = rv; rough[idx + 2] = rv; rough[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  const normalMap = heightToNormalTexture(heights, size, 1.8);
  const roughnessMap = new THREE.DataTexture(rough, size, size, THREE.RGBAFormat);
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.needsUpdate = true;
  return { map, normalMap, roughnessMap };
}

/** Alpha-cutout foliage bough texture (dilated edges so mipmaps never halo black). */
export function createDebrisFoliageTex(kind: 'pine' | 'oak', size = 256): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const rng = makeRng(kind === 'pine' ? 771 : 993);

  ctx.clearRect(0, 0, size, size);
  ctx.strokeStyle = kind === 'pine' ? '#3d2c1e' : '#4a3525';
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(size * 0.5, size * 0.96);
  ctx.quadraticCurveTo(size * 0.48, size * 0.5, size * 0.51, size * 0.08);
  ctx.stroke();

  if (kind === 'pine') {
    for (let b = 0; b < 12; b++) {
      const t = 0.12 + (b / 11) * 0.8;
      const sy = size * t;
      const spread = (0.14 + Math.sin(t * Math.PI) * 0.35) * size;
      for (const side of [-1, 1]) {
        const tx = size * 0.5 + side * spread;
        const ty = sy - size * 0.08;
        ctx.strokeStyle = '#382a1d';
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(size * 0.5, sy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        for (let n = 0; n < 26; n++) {
          const u = n / 25;
          const nx = size * 0.5 + (tx - size * 0.5) * u;
          const ny = sy + (ty - sy) * u;
          const ang = Math.atan2(ty - sy, tx - size * 0.5) + (rng() - 0.5) * 1.45;
          const len = 14 + rng() * 14;
          const shade = Math.round(48 + rng() * 34);
          ctx.strokeStyle = `rgb(${Math.round(shade * 0.62)}, ${shade + 24}, ${Math.round(shade * 0.55)})`;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(nx, ny);
          ctx.lineTo(nx + Math.cos(ang) * len, ny + Math.sin(ang) * len);
          ctx.stroke();
        }
      }
    }
  } else {
    for (let i = 0; i < 42; i++) {
      const a = rng() * Math.PI * 2;
      const r = Math.pow(rng(), 0.75) * size * 0.38;
      const lx = size * 0.5 + Math.cos(a) * r;
      const ly = size * 0.48 + Math.sin(a) * r * 1.05;
      ctx.save();
      ctx.translate(lx, ly);
      ctx.rotate(a + (rng() - 0.5) * 0.9);
      const g = Math.round(62 + rng() * 46);
      const rr = Math.round(g * (0.72 + rng() * 0.45));
      ctx.fillStyle = `rgb(${rr}, ${g + 8}, ${Math.round(g * 0.45)})`;
      ctx.beginPath();
      ctx.ellipse(0, 0, 18 + rng() * 10, 9 + rng() * 5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  const fillR = kind === 'pine' ? 40 : 62;
  const fillG = kind === 'pine' ? 68 : 78;
  const fillB = kind === 'pine' ? 38 : 34;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] < 20) {
      d[i] = fillR; d[i + 1] = fillG; d[i + 2] = fillB;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/** Weathered dark forged iron & flaking oxide rust PBR triplet (zero polka-dot rivets). */
export function createShearedMetalPbr(size = 256): PbrTextureTriplet {
  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const ctx = cCanvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const heights = new Float32Array(size * size);
  const rough = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const rustBase = tileNoise(u, v, 3, 71.1) * 0.62 + tileNoise(u, v, 7, 19.7) * 0.38;
      const flake = hash3(x * 0.55, y * 0.55, 2, 43);
      const streak = tileNoise(u * 4.0, v * 0.5, 6, 37.3);
      const isRust = rustBase + (flake - 0.5) * 0.24 > 0.52;
      const rustDeep = clamp01((rustBase - 0.52) * 3.0);
      const pit = flake < 0.08 ? 0.22 : 0.0;

      const idx = (y * size + x) * 4;
      heights[y * size + x] = clamp01(isRust ? 0.36 + flake * 0.28 - pit : 0.68 + streak * 0.16 - pit);
      if (isRust) {
        img.data[idx] = Math.round(78 + rustDeep * 42 + flake * 18);
        img.data[idx + 1] = Math.round(42 + rustDeep * 18 + flake * 10);
        img.data[idx + 2] = Math.round(28 + rustDeep * 8 + flake * 8);
      } else {
        const st = 46 + streak * 36 + flake * 12;
        img.data[idx] = Math.round(st * 0.96);
        img.data[idx + 1] = Math.round(st * 0.99);
        img.data[idx + 2] = Math.round(st * 1.04);
      }
      img.data[idx + 3] = 255;

      const rv = isRust ? Math.round(220 + flake * 28) : Math.round(82 + (1 - streak) * 54 + pit * 180);
      rough[idx] = rv; rough[idx + 1] = rv; rough[idx + 2] = rv; rough[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(cCanvas);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  const normalMap = heightToNormalTexture(heights, size, 3.2);
  const roughnessMap = new THREE.DataTexture(rough, size, size, THREE.RGBAFormat);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.needsUpdate = true;
  return { map, normalMap, roughnessMap };
}

/** Procedural soft radial ground contact decals: scorch AO, root pit mud, sawdust splinter ring. */
export function createGroundDecalTextures(size = 256): {
  scorchAo: THREE.CanvasTexture;
  rootPit: THREE.CanvasTexture;
  sawdust: THREE.CanvasTexture;
} {
  const makeRadial = (
    draw: (ctx: CanvasRenderingContext2D, r: number, rng: () => number) => void,
    seed: number
  ): THREE.CanvasTexture => {
    const c = document.createElement('canvas');
    c.width = size; c.height = size;
    const ctx = c.getContext('2d')!;
    draw(ctx, size * 0.5, makeRng(seed));
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };

  const scorchAo = makeRadial((ctx, r, rng) => {
    const g = ctx.createRadialGradient(r, r, r * 0.08, r, r, r);
    g.addColorStop(0.0, 'rgba(12,10,9,0.92)');
    g.addColorStop(0.45, 'rgba(22,19,17,0.68)');
    g.addColorStop(0.76, 'rgba(34,29,25,0.28)');
    g.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, r * 2, r * 2);
    for (let i = 0; i < 42; i++) {
      const a = rng() * Math.PI * 2;
      const d = r * (0.2 + rng() * 0.55);
      ctx.fillStyle = `rgba(18,16,14,${0.18 + rng() * 0.25})`;
      ctx.beginPath();
      ctx.ellipse(r + Math.cos(a) * d, r + Math.sin(a) * d, 8 + rng() * 20, 4 + rng() * 10, a, 0, Math.PI * 2);
      ctx.fill();
    }
  }, 101);

  const rootPit = makeRadial((ctx, r, rng) => {
    const g = ctx.createRadialGradient(r, r, r * 0.05, r, r, r);
    g.addColorStop(0.0, 'rgba(16,11,8,0.96)');
    g.addColorStop(0.42, 'rgba(42,29,19,0.88)');
    g.addColorStop(0.72, 'rgba(58,41,27,0.44)');
    g.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, r * 2, r * 2);
    for (let i = 0; i < 36; i++) {
      const a = rng() * Math.PI * 2;
      const d = r * (0.25 + rng() * 0.45);
      ctx.fillStyle = `rgba(76,54,36,${0.32 + rng() * 0.3})`;
      ctx.beginPath();
      ctx.arc(r + Math.cos(a) * d, r + Math.sin(a) * d, 3 + rng() * 8, 0, Math.PI * 2);
      ctx.fill();
    }
  }, 202);

  const sawdust = makeRadial((ctx, r, rng) => {
    for (let i = 0; i < 140; i++) {
      const a = rng() * Math.PI * 2;
      const d = r * Math.pow(rng(), 0.72) * 0.88;
      ctx.save();
      ctx.translate(r + Math.cos(a) * d, r + Math.sin(a) * d);
      ctx.rotate(rng() * Math.PI);
      const shade = Math.round(108 + rng() * 44);
      ctx.fillStyle = `rgba(${shade}, ${Math.round(shade * 0.79)}, ${Math.round(shade * 0.58)}, ${0.38 + (1 - d / r) * 0.36})`;
      ctx.fillRect(-(3 + rng() * 9), -(0.9 + rng() * 1.8), 6 + rng() * 16, 1.8 + rng() * 3.4);
      ctx.restore();
    }
  }, 303);

  return { scorchAo, rootPit, sawdust };
}

/** Crisp flat-faceted fractured rock slab: damp dark charcoal-slate exterior vs dusty cool granite interior. */
export function buildDualFaceStoneVariant(variant: 0 | 1 | 2): THREE.BufferGeometry {
  const seed = 101 + variant * 37;
  const rng = makeRng(seed);
  const detail = variant === 2 ? 1 : 2;
  const baseGeo = new THREE.IcosahedronGeometry(variant === 0 ? 0.46 : variant === 1 ? 0.38 : 0.23, detail);
  const bPos = baseGeo.attributes.position;

  const cutCount = variant === 0 ? 7 : variant === 1 ? 6 : 5;
  const planes: Array<{ nx: number; ny: number; nz: number; d: number }> = [];
  for (let p = 0; p < cutCount; p++) {
    const th = rng() * Math.PI * 2;
    const ph = Math.acos(2 * rng() - 1);
    planes.push({
      nx: Math.sin(ph) * Math.cos(th),
      ny: Math.cos(ph),
      nz: Math.sin(ph) * Math.sin(th),
      d: (variant === 2 ? 0.10 : 0.16) + rng() * 0.13,
    });
  }
  const sx = variant === 0 ? 1.44 : variant === 1 ? 0.88 : 1.18;
  const sy = variant === 0 ? 0.42 : variant === 1 ? 0.74 : 0.56;
  const sz = variant === 0 ? 0.94 : variant === 1 ? 1.28 : 0.82;
  const freshMask = new Float32Array(bPos.count);

  for (let i = 0; i < bPos.count; i++) {
    let x = bPos.getX(i);
    let y = bPos.getY(i);
    let z = bPos.getZ(i);
    const n = hash3(x * 9, y * 9, z * 9, seed);
    const ridge = Math.abs(Math.sin(x * 11 + y * 7 + z * 9 + seed)) * 0.14;
    x *= 0.80 + n * 0.34 + ridge;
    y *= 0.78 + n * 0.36;
    z *= 0.80 + n * 0.34 - ridge * 0.6;
    let cleaved = 0;
    for (let p = 0; p < planes.length; p++) {
      const pl = planes[p];
      const dot = x * pl.nx + y * pl.ny + z * pl.nz;
      if (dot > pl.d) {
        const push = dot - pl.d;
        x -= pl.nx * push * 0.97;
        y -= pl.ny * push * 0.97;
        z -= pl.nz * push * 0.97;
        cleaved = Math.max(cleaved, Math.min(1, push * 11));
      }
    }
    freshMask[i] = cleaved;
    bPos.setXYZ(i, x * sx, y * sy, z * sz);
  }

  // Carry cleaved mask through toNonIndexed() so every rock facet has razor-sharp flat shading
  baseGeo.setAttribute('freshMask', new THREE.BufferAttribute(freshMask, 1));
  const geo = takeNonIndexed(baseGeo);
  geo.computeVertexNormals();
  applyBoxUvs(geo, variant === 2 ? 2.8 : 1.7);

  const pos = geo.attributes.position;
  const fm = geo.attributes.freshMask;
  const norm = geo.attributes.normal;
  const col = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const f = fm.getX(i);
    const grit = 0.80 + hash3(pos.getX(i) * 14, pos.getY(i) * 14, pos.getZ(i) * 14, seed + 5) * 0.32;
    const moss = norm.getY(i) > 0.42 && f < 0.25 ? 0.14 : 0.0;
    const extR = (0.22 - moss * 0.35) * grit;
    const extG = (0.23 + moss * 0.25) * grit;
    const extB = (0.22 - moss * 0.4) * grit;
    const intR = 0.50 * grit, intG = 0.49 * grit, intB = 0.46 * grit;
    col[i * 3] = clamp01(extR + (intR - extR) * f);
    col[i * 3 + 1] = clamp01(extG + (intG - extG) * f);
    col[i * 3 + 2] = clamp01(extB + (intB - extB) * f);
  }
  geo.deleteAttribute('freshMask');
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return geo;
}

/** Multi-shard angular crushed aggregate gravel cluster (flat-shaded dark slate & dusty mortar). */
export function buildGravelChipGeo(seed = 613): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const rng = makeRng(seed);
  const shards = [
    { x: 0.0, y: 0.0, z: 0.0, r: 0.105, sy: 0.44 },
    { x: 0.085, y: -0.015, z: 0.055, r: 0.068, sy: 0.58 },
    { x: -0.075, y: -0.012, z: -0.048, r: 0.058, sy: 0.38 },
  ];
  for (let s = 0; s < shards.length; s++) {
    const sh = shards[s];
    const base = new THREE.OctahedronGeometry(sh.r, 0);
    const bp = base.attributes.position;
    for (let i = 0; i < bp.count; i++) {
      const n = hash3(bp.getX(i) * 18, bp.getY(i) * 18, bp.getZ(i) * 18, seed + s * 17);
      bp.setXYZ(
        i,
        bp.getX(i) * (0.72 + n * 0.78),
        bp.getY(i) * (sh.sy + n * 0.35),
        bp.getZ(i) * (0.68 + n * 0.72)
      );
    }
    base.rotateY(rng() * Math.PI);
    base.rotateZ((rng() - 0.5) * 0.6);
    base.translate(sh.x, sh.y, sh.z);
    const g = takeNonIndexed(base);
    g.computeVertexNormals();
    applyBoxUvs(g, 3.6);
    const tint = 0.24 + rng() * 0.16;
    paintColors(g, (_x, y) => {
      const bright = y > 0.02 ? tint + 0.14 : tint * 0.88;
      return [bright * 1.0, bright * 0.98, bright * 0.94];
    });
    parts.push(g);
  }
  return mergeSimpleGeos(parts);
}

/** Irregular chipped broken masonry & soot-stained mortar rubble clump (zero neat LEGO bricks). */
export function buildBrickClusterGeo(seed = 719): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const rng = makeRng(seed);
  const chunks = [
    { x: -0.075, y: 0.0, z: 0.01, w: 0.19, h: 0.078, d: 0.115, ry: 0.14, rz: 0.06 },
    { x: 0.095, y: 0.018, z: -0.025, w: 0.15, h: 0.068, d: 0.105, ry: -0.22, rz: -0.09 },
    { x: 0.005, y: 0.072, z: 0.008, w: 0.14, h: 0.062, d: 0.098, ry: 0.38, rz: 0.11 },
  ];
  for (let k = 0; k < chunks.length; k++) {
    const o = chunks[k];
    const raw = new THREE.BoxGeometry(o.w, o.h, o.d, 3, 2, 2);
    const rp = raw.attributes.position;
    for (let i = 0; i < rp.count; i++) {
      const x = rp.getX(i);
      const y = rp.getY(i);
      const z = rp.getZ(i);
      const n = hash3(x * 24, y * 24, z * 24, seed + k * 29);
      const corner = Math.abs(x) > o.w * 0.3 && Math.abs(z) > o.d * 0.3 ? 1 : 0;
      const chip = corner && n > 0.55 ? 0.68 : 0.88 + n * 0.24;
      rp.setXYZ(i, x * chip + (n - 0.5) * 0.018, y * (0.86 + n * 0.26), z * chip + (n - 0.5) * 0.016);
    }
    raw.rotateY(o.ry);
    raw.rotateZ(o.rz);
    raw.translate(o.x, o.y, o.z);
    const b = takeNonIndexed(raw);
    b.computeVertexNormals();
    applyBoxUvs(b, 2.8);
    const clayShade = 0.32 + rng() * 0.10;
    paintColors(b, (_x, y, _z, _nx, ny) => {
      if (y < o.y - o.h * 0.26 || (k === 1 && ny < -0.4)) return [0.39, 0.37, 0.33]; // crusty weathered mortar
      return [clayShade * 1.12, clayShade * 0.56, clayShade * 0.42]; // soot-darkened russet clay
    });
    parts.push(b);
  }
  // Irregular mortar clump binding the broken masonry shards
  const mortarRaw = new THREE.IcosahedronGeometry(0.068, 0);
  mortarRaw.scale(1.5, 0.45, 1.1);
  mortarRaw.translate(0.0, 0.042, 0.0);
  const mortar = takeNonIndexed(mortarRaw);
  mortar.computeVertexNormals();
  applyBoxUvs(mortar, 3.2);
  paintColors(mortar, () => [0.38, 0.36, 0.32]);
  parts.push(mortar);
  return mergeSimpleGeos(parts);
}

/** Multi-shard jagged fractured wood splinter bundle with muted dry-spruce heartwood. */
export function buildWoodSplinterGeo(seed = 823): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const rng = makeRng(seed);
  const blades = [
    { len: 0.46, w: 0.052, t: 0.016, oy: 0.0, oz: 0.0, ry: 0.0, rz: 0.0 },
    { len: 0.34, w: 0.036, t: 0.012, oy: 0.014, oz: 0.018, ry: 0.14, rz: 0.08 },
    { len: 0.28, w: 0.032, t: 0.011, oy: -0.012, oz: -0.015, ry: -0.18, rz: -0.06 },
  ];
  for (let b = 0; b < blades.length; b++) {
    const bl = blades[b];
    const raw = new THREE.BoxGeometry(bl.len, bl.w, bl.t, 4, 1, 1);
    const p = raw.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const t = clamp01((x + bl.len * 0.5) / bl.len);
      const taper = 1.0 - t * 0.90;
      const n = hash3(x * 16, p.getY(i) * 18, p.getZ(i) * 18, seed + b * 11);
      p.setY(i, p.getY(i) * taper + (n - 0.5) * 0.008);
      p.setZ(i, p.getZ(i) * (0.45 + taper * 0.55));
    }
    raw.rotateY(bl.ry + (rng() - 0.5) * 0.08);
    raw.rotateZ(bl.rz);
    raw.translate(0, bl.oy, bl.oz);
    const g = takeNonIndexed(raw);
    g.computeVertexNormals();
    applyBoxUvs(g, 2.6);
    paintColors(g, (x) => (x > -0.05 ? [0.54, 0.42, 0.29] : [0.21, 0.16, 0.12]));
    parts.push(g);
  }
  return mergeSimpleGeos(parts);
}

/** Dual-face splintered timber plank / beam with sharp non-indexed fracture ends & muted Nordic tones. */
export function buildDualFaceTimberVariant(variant: 0 | 1 | 2): THREE.BufferGeometry {
  const seed = 211 + variant * 43;
  const len = variant === 0 ? 1.98 : variant === 1 ? 1.18 : 0.72;
  const h = variant === 0 ? 0.13 : variant === 1 ? 0.18 : 0.06;
  const d = variant === 0 ? 0.26 : variant === 1 ? 0.18 : 0.11;
  const raw = new THREE.BoxGeometry(len, h, d, 9, 2, 2);
  const rp = raw.attributes.position;
  for (let i = 0; i < rp.count; i++) {
    let x = rp.getX(i);
    let y = rp.getY(i);
    let z = rp.getZ(i);
    const endT = Math.abs(x) / (len * 0.5);
    y += Math.sin(x * 2.4 + seed) * 0.02 + Math.cos(z * 14 + seed) * 0.008;
    z += Math.cos(x * 2.0 + seed * 0.6) * 0.016;
    if (endT > 0.62) {
      const tip = (endT - 0.62) / 0.38;
      const tooth = hash3(x * 3.1, y * 19, z * 15, seed);
      x += Math.sign(x) * (tooth - 0.28) * 0.46 * tip * (len / 1.6);
      y *= 1.0 - tip * (0.38 + 0.54 * (1 - tooth));
      z *= 1.0 - tip * (0.26 + 0.46 * tooth);
    }
    rp.setXYZ(i, x, y, z);
  }
  const geo = takeNonIndexed(raw);
  geo.computeVertexNormals();
  applyBoxUvs(geo, 1.35);
  paintColors(geo, (x, _y, z) => {
    const endFresh = clamp01((Math.abs(x) / (len * 0.5) - 0.58) / 0.28);
    const grain = 0.80 + 0.22 * Math.sin(z * 28 + x * 3 + seed);
    const extR = (variant === 1 ? 0.21 : 0.26) * grain;
    const extG = (variant === 1 ? 0.16 : 0.19) * grain;
    const extB = (variant === 1 ? 0.12 : 0.14) * grain;
    const intR = 0.56 * grain, intG = 0.43 * grain, intB = 0.30 * grain;
    return [
      extR + (intR - extR) * endFresh,
      extG + (intG - extG) * endFresh,
      extB + (intB - extB) * endFresh,
    ];
  });
  return geo;
}

/** Broken interior storytelling debris: mortise-and-tenon leg joint with nail or charred parchment page. */
export function buildInteriorPropGeo(variant: 0 | 1): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  if (variant === 0) {
    // Broken mortise-and-tenon wooden chair/table leg joint + snapped spindle + bent nail
    const legRaw = new THREE.CylinderGeometry(0.028, 0.036, 0.56, 6, 3);
    legRaw.rotateZ(0.24);
    const leg = takeNonIndexed(legRaw);
    leg.computeVertexNormals();
    applyBoxUvs(leg, 2.2);
    paintColors(leg, (_x, y) => (Math.abs(y) > 0.21 ? [0.54, 0.41, 0.28] : [0.24, 0.17, 0.12]));
    parts.push(leg);

    const railRaw = new THREE.BoxGeometry(0.42, 0.052, 0.044, 4, 1, 1);
    railRaw.rotateZ(-0.46);
    railRaw.translate(-0.08, 0.11, 0.03);
    const rail = takeNonIndexed(railRaw);
    rail.computeVertexNormals();
    applyBoxUvs(rail, 2.2);
    paintColors(rail, (x) => (x < -0.22 ? [0.52, 0.39, 0.27] : [0.26, 0.19, 0.14]));
    parts.push(rail);

    const spindleRaw = new THREE.BoxGeometry(0.024, 0.24, 0.024, 1, 2, 1);
    spindleRaw.rotateZ(0.65);
    spindleRaw.translate(0.11, -0.05, -0.02);
    const spindle = takeNonIndexed(spindleRaw);
    spindle.computeVertexNormals();
    applyBoxUvs(spindle, 2.8);
    paintColors(spindle, () => [0.36, 0.27, 0.19]);
    parts.push(spindle);
  } else {
    // Fluttering charred book/parchment page
    const p = new THREE.PlaneGeometry(0.32, 0.42, 3, 4);
    p.rotateX(-Math.PI / 2);
    const pos = p.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      pos.setY(i, Math.sin(x * 11) * 0.03 + Math.cos(z * 9) * 0.025);
    }
    p.computeVertexNormals();
    paintColors(p, (x, _y, z) => {
      const edge = Math.max(Math.abs(x) / 0.16, Math.abs(z) / 0.21);
      const char = edge > 0.72 ? 0.26 : 0.72;
      return [0.74 * char, 0.66 * char, 0.52 * char];
    });
    return p;
  }
  return mergeSimpleGeos(parts);
}

/** Cracked overlapping dark slate shingle cluster or bent corrugated oxidized iron plate. */
export function buildRoofShingleVariant(variant: 0 | 1): THREE.BufferGeometry {
  const seed = 313 + variant * 29;
  if (variant === 0) {
    const geo = new THREE.PlaneGeometry(1.65, 1.08, 10, 6);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      const rib = Math.sin(x * 16.5) * 0.035;
      const arch = x * x * 0.16 - z * z * 0.22;
      const curl = Math.max(0, x + z - 0.5) * 0.48;
      const edge = Math.max(Math.abs(x) / 0.825, Math.abs(z) / 0.54);
      if (edge > 0.82) {
        const n = hash3(x * 5, 0, z * 5, seed);
        x += (n - 0.5) * 0.18;
        z += (n - 0.5) * 0.14;
      }
      pos.setXYZ(i, x, y + rib + arch + curl, z);
    }
    geo.computeVertexNormals();
    paintColors(geo, (x, _y, z) => {
      const rust = 0.5 + 0.5 * Math.sin(x * 4.5 + z * 5.2 + seed);
      return [0.22 + rust * 0.18, 0.17 + rust * 0.06, 0.16 + rust * 0.04];
    });
    return geo;
  }

  // 3 irregular cracked dark slate roof tiles with chipped corners (flat-shaded)
  const parts: THREE.BufferGeometry[] = [];
  const tiles = [
    { x: -0.09, y: 0.0, z: 0.02, w: 0.42, d: 0.31, ry: -0.22, rz: 0.04 },
    { x: 0.12, y: 0.028, z: -0.04, w: 0.38, d: 0.29, ry: 0.34, rz: -0.06 },
    { x: 0.01, y: 0.052, z: 0.08, w: 0.28, d: 0.22, ry: 0.88, rz: 0.08 },
  ];
  for (let k = 0; k < tiles.length; k++) {
    const t = tiles[k];
    const raw = new THREE.BoxGeometry(t.w, 0.032, t.d, 3, 1, 2);
    const p = raw.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const z = p.getZ(i);
      const n = hash3(x * 11, p.getY(i) * 11, z * 11, seed + k * 19);
      const diag = Math.abs(x) > t.w * 0.3 && Math.abs(z) > t.d * 0.3;
      if (diag && n > 0.48) {
        p.setX(i, x * 0.68);
        p.setZ(i, z * 0.72);
      } else {
        p.setX(i, x + (n - 0.5) * 0.028);
        p.setZ(i, z + (n - 0.5) * 0.024);
      }
    }
    raw.rotateY(t.ry);
    raw.rotateZ(t.rz);
    raw.translate(t.x, t.y, t.z);
    const g = takeNonIndexed(raw);
    g.computeVertexNormals();
    applyBoxUvs(g, 2.5);
    paintColors(g, (x) => {
      const edgeFresh = Math.abs(x - t.x) > t.w * 0.34 ? 0.5 : 0.0;
      const b = 0.17 + edgeFresh * 0.24;
      const moss = k === 1 && x > 0.1 ? 0.06 : 0.0;
      return [b * 0.96, b * 0.99 + moss, b * 1.03];
    });
    parts.push(g);
  }
  return mergeSimpleGeos(parts);
}

/** Realistic torn wrought-iron bar / bent steel rebar lattice fragment. */
export function buildTwistedMetalGeo(seed = 409): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const main = new THREE.CylinderGeometry(0.036, 0.046, 1.85, 6, 6);
  main.rotateZ(Math.PI / 2);
  const p = main.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    p.setY(i, p.getY(i) + Math.sin(x * 2.2 + seed) * 0.12 + x * x * 0.08);
    p.setZ(i, p.getZ(i) + Math.cos(x * 2.6 - seed) * 0.09);
  }
  main.computeVertexNormals();
  paintColors(main, (x) => {
    const sheared = clamp01((Math.abs(x) - 0.72) / 0.2);
    return [0.22 + sheared * 0.65, 0.20 + sheared * 0.65, 0.21 + sheared * 0.68];
  });
  parts.push(main);

  const strut = new THREE.CylinderGeometry(0.025, 0.028, 0.78, 5, 2);
  strut.rotateZ(0.65);
  strut.rotateY(0.3);
  strut.translate(-0.18, 0.12, 0.04);
  strut.computeVertexNormals();
  paintColors(strut, () => [0.28, 0.22, 0.21]);
  parts.push(strut);

  return mergeSimpleGeos(parts);
}

/** Ragged torn canvas / banner cloth tatter with UV mapping for weave alpha texture. */
export function buildClothTatterGeo(seed = 509): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(1.05, 0.72, 6, 4);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    y += Math.sin(x * 4.8 + seed) * 0.08 + Math.cos(z * 5.2 - seed) * 0.06;
    if (Math.abs(x) > 0.35 || Math.abs(z) > 0.24) {
      const n = hash3(x * 7, 0, z * 7, seed);
      x += (n - 0.5) * 0.2;
      z += (n - 0.5) * 0.16;
    }
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  paintColors(geo, (x, _y, z) => {
    const soot = 0.55 + 0.45 * hash3(x * 4, 1, z * 4, seed);
    return [0.74 * soot, 0.68 * soot, 0.56 * soot];
  });
  return geo;
}

/** Multi-card crossed leafy branch / pine bough geometry. */
export function buildFoliageBoughGeo(seed = 607): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const cards = [
    { rx: -Math.PI / 2 + 0.15, ry: 0, rz: 0, w: 1.45, h: 1.55, y: 0.05 },
    { rx: -Math.PI / 2 + 0.52, ry: 0.65, rz: 0.15, w: 1.25, h: 1.35, y: 0.16 },
    { rx: -Math.PI / 2 - 0.45, ry: -0.75, rz: -0.1, w: 1.18, h: 1.25, y: 0.14 },
  ];
  for (let i = 0; i < cards.length; i++) {
    const c = cards[i];
    const g = new THREE.PlaneGeometry(c.w, c.h, 2, 2);
    const p = g.attributes.position;
    for (let v = 0; v < p.count; v++) {
      const py = p.getY(v);
      p.setZ(v, -(py * py) * 0.18 + (hash3(v, i, 1, seed) - 0.5) * 0.08);
    }
    g.rotateX(c.rx);
    g.rotateY(c.ry);
    g.rotateZ(c.rz);
    g.translate(0, c.y, 0);
    g.computeVertexNormals();
    paintColors(g, () => [0.92, 0.94, 0.90]);
    parts.push(g);
  }
  return mergeSimpleGeos(parts);
}

/** Single fluttering leaf / pine needle cluster card. */
export function buildLeafClusterCardGeo(): THREE.BufferGeometry {
  const g = new THREE.PlaneGeometry(0.46, 0.46, 2, 2);
  g.rotateX(-Math.PI / 2);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const z = p.getZ(i);
    p.setY(i, (x * x - z * z) * 0.55);
  }
  g.computeVertexNormals();
  paintColors(g, () => [0.9, 0.95, 0.85]);
  return g;
}

/**
 * Gnarled root-flared tree stump with asymmetric flat-bladed splinter planks,
 * peeling weathered bark flaps, and muted dry-spruce heartwood (no bright orange cones).
 */
export function buildDetailedStumpGeo(seed = 21): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const baseH = 0.90;
  const trunk = new THREE.CylinderGeometry(0.28, 0.62, baseH, 14, 5, false);
  trunk.translate(0, baseH * 0.5 - 0.28, 0);
  const pos = trunk.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    const r = Math.hypot(x, z);
    const t = clamp01((y + 0.28) / baseH);
    if (t < 0.55 && r > 0.04) {
      const flute = 1.0 + Math.sin(ang * 5.0 + seed) * 0.32 * (1 - t / 0.55) + Math.cos(ang * 3.0 - seed) * 0.14 * (1 - t / 0.55);
      x *= flute; z *= flute;
    }
    if (t > 0.85 && r < 0.28) {
      // Slightly hollowed split crater top so splinters frame a real broken core
      y -= (1 - r / 0.28) * 0.11 + hash3(x * 8, 0, z * 8, seed) * 0.06;
    }
    pos.setXYZ(i, x, y, z);
  }
  const trunkFlat = takeNonIndexed(trunk);
  trunkFlat.computeVertexNormals();
  applyBoxUvs(trunkFlat, 1.75);
  paintColors(trunkFlat, (_x, y, _z, _nx, ny) => {
    if (ny > 0.55) return [0.50, 0.38, 0.26];
    const mossBase = clamp01(1.0 - (y + 0.15) / 0.42);
    const bark = 0.19 + 0.09 * (1 - clamp01(y / 0.9));
    return [bark * (1.08 - mossBase * 0.28), bark * (0.90 + mossBase * 0.12), bark * (0.72 - mossBase * 0.22)];
  });
  parts.push(trunkFlat);

  // 11 asymmetric flat-bladed heartwood splinter planks (varied width/thickness/tilt, NOT cones!)
  const rng = makeRng(seed + 41);
  for (let k = 0; k < 11; k++) {
    const a = (k / 11) * Math.PI * 2 + (rng() - 0.5) * 0.34;
    const rad = 0.08 + rng() * 0.18;
    const sh = 0.24 + rng() * 0.62;
    const sw = 0.055 + rng() * 0.075;
    const st = 0.022 + rng() * 0.028;
    const raw = new THREE.BoxGeometry(sw, sh, st, 2, 3, 1);
    const sp = raw.attributes.position;
    for (let i = 0; i < sp.count; i++) {
      const sy = sp.getY(i) + sh * 0.5;
      const u = clamp01(sy / sh);
      const n = hash3(sp.getX(i) * 20, sy * 14, sp.getZ(i) * 20, seed + k * 13);
      sp.setX(i, sp.getX(i) * (1.0 - u * (0.62 + n * 0.28)));
      sp.setZ(i, sp.getZ(i) * (1.0 - u * 0.58));
      sp.setY(i, sy + (u > 0.7 ? (n - 0.4) * 0.12 : 0));
    }
    raw.rotateY(a + Math.PI * 0.5 + (rng() - 0.5) * 0.55);
    raw.rotateZ((rng() - 0.5) * 0.28);
    raw.rotateX((rng() - 0.5) * 0.22);
    raw.translate(Math.cos(a) * rad, 0.52, Math.sin(a) * rad);
    const shard = takeNonIndexed(raw);
    shard.computeVertexNormals();
    applyBoxUvs(shard, 2.3);
    paintColors(shard, (_x, y) => {
      const tip = clamp01((y - 0.55) / sh);
      return [0.46 + tip * 0.13, 0.35 + tip * 0.10, 0.24 + tip * 0.08];
    });
    parts.push(shard);
  }
  // 5 irregular curled dark bark flaps peeling outward near snap collar
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * Math.PI * 2 + rng() * 0.55;
    const rawFlap = new THREE.BoxGeometry(0.13 + rng() * 0.05, 0.32 + rng() * 0.12, 0.028, 2, 2, 1);
    rawFlap.translate(0, 0.16, 0);
    rawFlap.rotateX(0.38 + rng() * 0.42);
    rawFlap.rotateY(a);
    rawFlap.translate(Math.cos(a) * 0.28, 0.44, Math.sin(a) * 0.28);
    const flap = takeNonIndexed(rawFlap);
    flap.computeVertexNormals();
    applyBoxUvs(flap, 2.0);
    paintColors(flap, (_x, y) => (y > 0.60 ? [0.42, 0.31, 0.22] : [0.18, 0.14, 0.11]));
    parts.push(flap);
  }
  return mergeSimpleGeos(parts);
}

/**
 * Uprooted wet rootball earth clump — meant to render with dedicated wetSoilMat!
 * Contains organic peat mass + protruding twisted roots with pale broken tips.
 */
export function buildRootballGeo(seed = 811): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const dirt = new THREE.IcosahedronGeometry(0.92, 2);
  const dp = dirt.attributes.position;
  for (let i = 0; i < dp.count; i++) {
    let x = dp.getX(i);
    let y = dp.getY(i);
    let z = dp.getZ(i);
    const n = hash3(x * 4, y * 4, z * 4, seed);
    x *= 1.32 * (0.76 + n * 0.48);
    y *= 0.64 * (0.78 + n * 0.38);
    z *= 1.28 * (0.76 + n * 0.48);
    dp.setXYZ(i, x, y, z);
  }
  dirt.translate(0, 0.26, 0);
  dirt.computeVertexNormals();
  applyBoxUvs(dirt, 1.8);
  paintColors(dirt, (_x, y) => (y > 0.35 ? [0.46, 0.39, 0.32] : [0.24, 0.19, 0.15]));
  parts.push(dirt);

  const rng = makeRng(seed + 13);
  for (let k = 0; k < 11; k++) {
    const a = (k / 11) * Math.PI * 2 + (rng() - 0.5) * 0.3;
    const len = 0.88 + rng() * 0.92;
    const r = new THREE.CylinderGeometry(0.018, 0.115, len, 6, 3);
    r.translate(0, len * 0.5, 0);
    r.rotateZ(0.82 + rng() * 0.58);
    r.rotateY(a);
    r.translate(Math.cos(a) * 0.34, 0.26, Math.sin(a) * 0.34);
    r.computeVertexNormals();
    paintColors(r, (_x, y) => {
      const tip = clamp01(y / len);
      return [0.55 + tip * 0.42, 0.42 + tip * 0.38, 0.30 + tip * 0.30];
    });
    parts.push(r);
  }
  return mergeSimpleGeos(parts);
}

/**
 * Detailed snapped tree trunk oriented along local X (matches tipping tree length exactly!).
 */
export function buildDetailedTrunkVariant(variant: 0 | 1): THREE.BufferGeometry {
  const seed = variant === 0 ? 33 : 91;
  const len = variant === 0 ? 7.6 : 5.8;
  const parts: THREE.BufferGeometry[] = [];
  const trunk = new THREE.CylinderGeometry(variant === 0 ? 0.10 : 0.15, 0.34, len, 10, 8, false);
  trunk.rotateZ(Math.PI / 2);
  const p = trunk.attributes.position;
  for (let i = 0; i < p.count; i++) {
    let x = p.getX(i);
    let y = p.getY(i);
    let z = p.getZ(i);
    const t = (x + len * 0.5) / len;
    const bend = variant === 0 ? 0.12 : 0.26;
    y += Math.sin(t * Math.PI * 1.25 + seed) * bend;
    z += Math.cos(t * Math.PI * 1.1 - seed) * bend * 0.65;
    if (t < 0.08) {
      const ang = Math.atan2(z, y);
      x -= (0.45 + 0.55 * Math.sin(ang * 7.0 + seed)) * 0.48;
    }
    const ridge = 1.0 + 0.09 * Math.sin(Math.atan2(z, y) * 7.0 + x * 2.3);
    p.setXYZ(i, x, y * ridge, z * ridge);
  }
  trunk.computeVertexNormals();
  applyBoxUvs(trunk, 1.8);
  paintColors(trunk, (x) => {
    const t = (x + len * 0.5) / len;
    if (t < 0.11) return [0.54, 0.42, 0.29];
    const c = 0.20 + 0.10 * t;
    return [c * 1.10, c * 0.88, c * 0.70];
  });
  parts.push(trunk);

  const rng = makeRng(seed + 17);
  const stubCount = variant === 0 ? 6 : 5;
  for (let k = 0; k < stubCount; k++) {
    const t = 0.24 + (k / stubCount) * 0.62;
    const bx = -len * 0.5 + t * len;
    const a = k * 2.35 + rng() * 0.8;
    const slen = (variant === 0 ? 0.9 : 1.35) * (0.65 + rng() * 0.6);
    const st = new THREE.CylinderGeometry(0.025, 0.072, slen, 5, 2);
    st.translate(0, slen * 0.5, 0);
    st.rotateX(Math.PI * 0.35 + rng() * 0.3);
    st.rotateY(a);
    st.rotateZ(-Math.PI * 0.18);
    st.translate(bx, 0, 0);
    st.computeVertexNormals();
    paintColors(st, (_x, y) => (Math.abs(y) > slen * 0.4 ? [0.52, 0.40, 0.27] : [0.22, 0.17, 0.13]));
    parts.push(st);
  }
  return mergeSimpleGeos(parts);
}

/**
 * Generates an upright tipping tree matching the EXACT length/silhouette of buildDetailedTrunkVariant
 * with a gnarled bark-ridged bent trunk, snapped splinter base collar, protruding branch stubs,
 * and drooping multi-angle volumetric boughs (no smooth broomstick or flat paper umbrellas).
 */
export function buildTippingTreeMesh(
  kind: 'pine' | 'oak' | 'dead',
  barkMat: THREE.Material,
  folMat: THREE.Material
): { group: THREE.Group; disposables: THREE.BufferGeometry[]; length: number } {
  const group = new THREE.Group();
  const disposables: THREE.BufferGeometry[] = [];
  const trunkH = kind === 'oak' ? 5.8 : 7.6;
  const seed = kind === 'oak' ? 91 : 33;
  const rng = makeRng(seed + 11);

  const trunkGeo = new THREE.CylinderGeometry(kind === 'oak' ? 0.14 : 0.09, 0.35, trunkH, 10, 8, false);
  trunkGeo.translate(0, trunkH * 0.5, 0);
  const tp = trunkGeo.attributes.position;
  for (let i = 0; i < tp.count; i++) {
    let x = tp.getX(i);
    let y = tp.getY(i);
    let z = tp.getZ(i);
    const t = clamp01(y / trunkH);
    const bend = kind === 'oak' ? 0.24 : 0.12;
    x += Math.sin(t * Math.PI * 1.25 + seed) * bend;
    z += Math.cos(t * Math.PI * 1.1 - seed) * bend * 0.65;
    const ridge = 1.0 + 0.11 * Math.sin(Math.atan2(z, x) * 7.0 + y * 2.1);
    x *= ridge;
    z *= ridge;
    // Jagged torn bottom fracture ring so it visually breaks off the stump
    if (t < 0.08) {
      const ang = Math.atan2(z, x);
      y -= (0.28 + 0.45 * Math.sin(ang * 6.0 + seed)) * 0.34;
    }
    tp.setXYZ(i, x, y, z);
  }
  const trunkFlat = takeNonIndexed(trunkGeo);
  trunkFlat.computeVertexNormals();
  paintColors(trunkFlat, (_x, y) => (y < 0.52 ? [0.52, 0.40, 0.27] : [0.21 + (y / trunkH) * 0.06, 0.17 + (y / trunkH) * 0.04, 0.13 + (y / trunkH) * 0.03]));
  applyBoxUvs(trunkFlat, 1.8);
  const trunk = new THREE.Mesh(trunkFlat, barkMat);
  trunk.castShadow = true;
  group.add(trunk);
  disposables.push(trunkFlat);

  // Protruding snapped side branch stubs along trunk for real falling silhouette
  const stubCount = kind === 'dead' ? 7 : 5;
  for (let i = 0; i < stubCount; i++) {
    const slen = kind === 'dead' ? (1.45 + rng() * 0.85) : (0.75 + rng() * 0.72);
    const bgRaw = new THREE.CylinderGeometry(0.018, kind === 'dead' ? 0.075 : 0.058, slen, 5, 2);
    bgRaw.translate(0, slen * 0.5, 0);
    bgRaw.rotateZ((i % 2 === 0 ? 1 : -1) * (0.68 + rng() * 0.38));
    bgRaw.rotateY(i * 1.95 + rng() * 0.4);
    bgRaw.translate(0, (kind === 'oak' ? 2.1 : 1.9) + i * (kind === 'dead' ? 0.72 : 0.88), 0);
    const bg = takeNonIndexed(bgRaw);
    bg.computeVertexNormals();
    applyBoxUvs(bg, 2.0);
    paintColors(bg, (_x, y) => (y > slen * 0.65 && kind !== 'dead' ? [0.46, 0.35, 0.24] : [0.21, 0.17, 0.14]));
    const bm = new THREE.Mesh(bg, barkMat);
    bm.castShadow = true;
    group.add(bm);
    disposables.push(bg);
  }

  if (kind !== 'dead') {
    const boughGeo = buildFoliageBoughGeo(kind === 'pine' ? 611 : 711);
    disposables.push(boughGeo);
    const tiers = kind === 'pine' ? 7 : 6;
    for (let i = 0; i < tiers; i++) {
      const m = new THREE.Mesh(boughGeo, folMat);
      const t = i / Math.max(1, tiers - 1);
      const sc = kind === 'pine' ? (1.92 - t * 1.18) : (1.55 + (1 - Math.abs(t - 0.45)) * 0.42);
      m.scale.set(sc, sc * (0.85 + rng() * 0.32), sc * (0.88 + rng() * 0.26));
      const ang = i * 2.25 + rng() * 0.35;
      const rad = kind === 'oak' ? (0.48 + rng() * 0.42) : (0.14 + (1 - t) * 0.28);
      m.position.set(
        Math.cos(ang) * rad,
        kind === 'pine' ? 2.4 + t * 4.7 : 3.25 + t * 2.15,
        Math.sin(ang) * rad
      );
      // Slight droop tilt so boughs never read as flat horizontal discs
      m.rotation.set((rng() - 0.5) * 0.42 + (kind === 'pine' ? 0.22 : 0), ang, (rng() - 0.5) * 0.36);
      m.castShadow = true;
      group.add(m);
    }
  }
  return { group, disposables, length: trunkH };
}

/**
 * Generates a multi-layered fractured masonry/timber wall slab for realistic hinged
 * architectural collapse: diagonal jagged fracture edge, flat-faceted cleaved stone rim blocks,
 * and protruding interior timber joists / bent studs. Origin sits at bottom edge.
 */
export function buildTippingWallPanelGeo(
  w: number,
  h: number,
  thickness: number,
  seed: number,
  isWood: boolean
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const mainRaw = new THREE.BoxGeometry(w, h, thickness, 7, 5, 2);
  mainRaw.translate(0, h * 0.5, 0);
  const pos = mainRaw.attributes.position;
  const diagTilt = ((seed % 2 === 0 ? 1 : -1) * 0.24);
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const tx = x / Math.max(0.5, w * 0.5);
    const shearCap = h * (0.78 + tx * diagTilt) + (hash3(x * 2.4, 1, z * 3, seed) - 0.5) * 0.72;
    if (y > shearCap) y = shearCap;
    if (Math.abs(tx) > 0.78) {
      x += Math.sign(tx) * (hash3(y * 3.1, z * 5, 2, seed) - 0.45) * 0.28;
    }
    z += (hash3(x * 3.2, y * 3.2, z * 4.0, seed + 5) - 0.5) * 0.085;
    pos.setXYZ(i, x, y, z);
  }
  const main = takeNonIndexed(mainRaw);
  main.computeVertexNormals();
  applyBoxUvs(main, isWood ? 1.05 : 0.78);
  paintColors(main, (_x, y, _z, _nx, _ny, nz) => {
    const edge = clamp01((y - h * 0.58) / (h * 0.34));
    const interior = nz < -0.35 ? 0.74 : 1.0;
    const soot = 0.76 + 0.24 * clamp01(y / Math.max(0.5, h));
    if (isWood) {
      return [
        (0.21 + edge * 0.25) * interior * soot,
        (0.16 + edge * 0.19) * interior * soot,
        (0.12 + edge * 0.13) * interior * soot,
      ];
    }
    return [
      (0.25 + edge * 0.22) * interior * soot,
      (0.24 + edge * 0.21) * interior * soot,
      (0.23 + edge * 0.19) * interior * soot,
    ];
  });
  parts.push(main);

  // Flat-faceted cleaved rim blocks & protruding broken rafters/studs along jagged fracture crest
  const rng = makeRng(seed + 17);
  const toothCount = Math.max(4, Math.floor(w / 0.85));
  for (let i = 0; i < toothCount; i++) {
    const u = (i + 0.5) / toothCount;
    const tx = (u - 0.5) * w * 0.88;
    const crestY = h * (0.76 + ((tx / Math.max(0.5, w * 0.5)) * diagTilt));
    const tbRaw = new THREE.BoxGeometry(
      isWood ? 0.13 + rng() * 0.06 : 0.38 + rng() * 0.28,
      isWood ? 0.45 + rng() * 0.55 : 0.28 + rng() * 0.26,
      thickness * (0.72 + rng() * 0.35),
      2, 2, 1
    );
    const tbp = tbRaw.attributes.position;
    for (let v = 0; v < tbp.count; v++) {
      const n = hash3(tbp.getX(v) * 14, tbp.getY(v) * 14, tbp.getZ(v) * 14, seed + i * 19);
      tbp.setXYZ(v, tbp.getX(v) * (0.78 + n * 0.36), tbp.getY(v) * (0.76 + n * 0.40), tbp.getZ(v) * (0.82 + n * 0.28));
    }
    tbRaw.rotateZ((rng() - 0.5) * (isWood ? 0.32 : 0.24));
    tbRaw.rotateX((rng() - 0.5) * 0.18);
    tbRaw.translate(tx, crestY + (rng() - 0.35) * 0.22, (rng() - 0.5) * 0.10);
    const tb = takeNonIndexed(tbRaw);
    tb.computeVertexNormals();
    applyBoxUvs(tb, 1.4);
    paintColors(tb, () => (isWood ? [0.46, 0.35, 0.24] : [0.39, 0.38, 0.35]));
    parts.push(tb);
  }
  return mergeSimpleGeos(parts);
}

/**
 * Generates an articulated archetype-specific hyperrealistic ruined shell replacing
 * any destroyed structure, complete with protruding stepped ashlar edge blocks,
 * exposed interior timber framing, bent protruding rebar, and foundation skirts (-2.2m).
 */
export function buildArchetypeRuinShell(
  archetype: BuildingRuinArchetype,
  width: number,
  depth: number,
  wallHeight: number,
  seed: number,
  stoneMat: THREE.Material,
  woodMat: THREE.Material,
  metalMat: THREE.Material,
  clothMat: THREE.Material,
  emberMat: THREE.Material
): { group: THREE.Group; disposables: THREE.BufferGeometry[] } {
  const group = new THREE.Group();
  const disposables: THREE.BufferGeometry[] = [];
  const rng = makeRng(seed);

  const add = (
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    x = 0, y = 0, z = 0,
    rx = 0, ry = 0, rz = 0,
    shadow = true
  ): THREE.Mesh => {
    disposables.push(geo);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, y, z);
    m.rotation.set(rx, ry, rz);
    m.castShadow = shadow;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };

  /** Articulated fractured masonry wall with protruding edge ashlar blocks & bent iron rebar. */
  const makeArticulatedWall = (len: number, thickness: number, maxH: number): THREE.Group => {
    const wg = new THREE.Group();
    const skirt = 2.2;
    const geo = new THREE.BoxGeometry(len, maxH + skirt, thickness, 14, 5, 1);
    geo.translate(0, maxH * 0.5 - skirt * 0.5, 0);
    const pos = geo.attributes.position;
    const ridgeHeights: number[] = [];
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      if (y > 0.15) {
        const tx = (x / (len * 0.5) + 1) * 0.5;
        const cornerKeep = Math.pow(Math.abs(tx - 0.5) * 2, 1.35);
        const tooth = hash3(x * 1.9, 2, z * 1.9, seed + len) * 0.92;
        const capH = maxH * (0.18 + cornerKeep * 0.66) + tooth * 0.52;
        if (y > capH) y = capH;
        z += (hash3(x * 2, y * 2, z * 2, seed) - 0.5) * 0.14;
      }
      pos.setXYZ(i, x, y, z);
    }
    geo.computeVertexNormals();
    applyBoxUvs(geo, 0.72);
    paintColors(geo, (_x, y) => {
      const topFresh = clamp01((y - maxH * 0.54) / (maxH * 0.42));
      const base = y < 0 ? 0.22 : 0.29 + 0.22 * topFresh;
      return [base * 0.98, base * 0.97, base * 0.94];
    });
    disposables.push(geo);
    const wallMesh = new THREE.Mesh(geo, stoneMat);
    wallMesh.castShadow = true;
    wallMesh.receiveShadow = true;
    wg.add(wallMesh);

    // Individual protruding flat-faceted cleaved rock blocks along the jagged top break
    const blockCount = Math.max(3, Math.floor(len / 0.85));
    for (let b = 0; b < blockCount; b++) {
      const bx = ((b + 0.5) / blockCount - 0.5) * len * 0.92;
      const tx = (bx / (len * 0.5) + 1) * 0.5;
      const by = maxH * (0.18 + Math.pow(Math.abs(tx - 0.5) * 2, 1.35) * 0.62) + (rng() - 0.25) * 0.35;
      ridgeHeights.push(by);
      const sbRaw = new THREE.BoxGeometry(0.42 + rng() * 0.34, 0.24 + rng() * 0.18, thickness * (0.95 + rng() * 0.24), 2, 1, 2);
      const sbp = sbRaw.attributes.position;
      for (let v = 0; v < sbp.count; v++) {
        const n = hash3(sbp.getX(v) * 10, sbp.getY(v) * 10, sbp.getZ(v) * 10, seed + b * 23);
        sbp.setXYZ(v, sbp.getX(v) * (0.80 + n * 0.34), sbp.getY(v) * (0.78 + n * 0.36), sbp.getZ(v) * (0.84 + n * 0.28));
      }
      const stoneB = takeNonIndexed(sbRaw);
      stoneB.computeVertexNormals();
      applyBoxUvs(stoneB, 1.35);
      const shade = 0.40 - rng() * 0.10;
      paintColors(stoneB, () => [shade * 1.0, shade * 0.98, shade * 0.94]);
      disposables.push(stoneB);
      const bm = new THREE.Mesh(stoneB, stoneMat);
      bm.position.set(bx, by, (rng() - 0.5) * 0.1);
      bm.rotation.set((rng() - 0.5) * 0.22, (rng() - 0.5) * 0.25, (rng() - 0.5) * 0.28);
      bm.castShadow = true;
      bm.receiveShadow = true;
      wg.add(bm);

      // Bent protruding iron rebar rods on selected breaks
      if (b % 3 === 1 && len > 2.2) {
        const rebar = new THREE.CylinderGeometry(0.016, 0.02, 0.55 + rng() * 0.42, 4);
        rebar.translate(0, 0.28, 0);
        paintColors(rebar, () => [0.46, 0.28, 0.22]);
        disposables.push(rebar);
        const rm = new THREE.Mesh(rebar, metalMat);
        rm.position.set(bx, by + 0.05, (rng() - 0.5) * thickness * 0.4);
        rm.rotation.set((rng() - 0.5) * 0.9, rng() * 3.1, (rng() - 0.5) * 0.9);
        wg.add(rm);
      }
    }
    return wg;
  };

  const timberGeo = buildDualFaceTimberVariant(0);
  const stoneChunk = buildDualFaceStoneVariant(0);
  const addRubbleRing = (count: number, spreadX: number, spreadZ: number, scaleMin = 0.7, scaleMax = 1.55): void => {
    disposables.push(stoneChunk);
    for (let i = 0; i < count; i++) {
      const m = new THREE.Mesh(stoneChunk, stoneMat);
      const a = rng() * Math.PI * 2;
      const sc = scaleMin + rng() * (scaleMax - scaleMin);
      m.position.set(
        Math.cos(a) * (spreadX * 0.24 + rng() * spreadX * 0.40),
        sc * 0.16,
        Math.sin(a) * (spreadZ * 0.24 + rng() * spreadZ * 0.40)
      );
      m.rotation.set(rng() * 3.1, rng() * 3.1, rng() * 3.1);
      m.scale.set(sc * (0.72 + rng() * 0.62), sc * (0.42 + rng() * 0.52), sc * (0.68 + rng() * 0.58));
      m.castShadow = true;
      m.receiveShadow = true;
      group.add(m);
    }
  };

  const addEmberFloor = (rad: number): void => {
    // Irregular multi-lobe scorched debris floor patch (eliminates flat circular orange sticker look!)
    const eg = new THREE.CircleGeometry(rad, 20);
    const ep = eg.attributes.position;
    for (let i = 1; i < ep.count; i++) {
      const ex = ep.getX(i);
      const ey = ep.getY(i);
      const ang = Math.atan2(ey, ex);
      const lobe = 0.58 + 0.36 * Math.sin(ang * 3.0 + seed) + 0.22 * Math.cos(ang * 5.0 - seed * 0.7);
      ep.setXY(i, ex * lobe, ey * lobe);
    }
    eg.rotateX(-Math.PI / 2);
    eg.computeVertexNormals();
    add(eg, emberMat, 0, 0.06, 0, 0, rng() * Math.PI * 2, 0, false);
  };

  switch (archetype) {
    case 'gate': {
      for (const side of [-1, 1]) {
        const px = side * (width * 0.42);
        const wObj = makeArticulatedWall(1.75, 1.75, wallHeight * 0.72);
        wObj.position.set(px, 0, 0);
        group.add(wObj);
        const leafG = buildTwistedMetalGeo(seed + side * 7);
        const leaf = new THREE.Mesh(leafG, metalMat);
        leaf.position.set(px - side * 1.45, 0.75, 0.85 + rng() * 0.6);
        leaf.rotation.set(0.38, side * 0.62, side * 0.28);
        leaf.scale.set(1.55, 1.35, 1.25);
        leaf.castShadow = true;
        group.add(leaf);
        disposables.push(leafG);
        for (let b = 0; b < 4; b++) {
          add(buildTwistedMetalGeo(seed + b * 19 + side), metalMat, px - side * (0.8 + b * 0.55), 0.35 + rng() * 0.5, (rng() - 0.5) * 1.4, rng() * 0.8, rng() * 2.2, rng() * 0.6);
        }
      }
      addRubbleRing(18, width * 0.88, depth * 1.25, 0.65, 1.35);
      break;
    }

    case 'tower': {
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          add(buildTwistedMetalGeo(seed + sx * 5 + sz * 11), metalMat, sx * 0.75, 1.0, sz * 0.75, 0.4 * sz, rng() * 0.8, 1.1 * sx);
        }
      }
      const mastLen = Math.max(8.5, wallHeight * 1.2);
      const mast = new THREE.CylinderGeometry(0.08, 0.22, mastLen, 6, 4);
      mast.rotateZ(Math.PI * 0.46);
      mast.translate(mastLen * 0.42, 0.62, 0.2);
      mast.computeVertexNormals();
      paintColors(mast, () => [0.28, 0.22, 0.20]);
      add(mast, metalMat);
      addRubbleRing(12, 4.6, 4.6, 0.45, 1.05);
      addEmberFloor(1.8);
      break;
    }

    case 'palisade': {
      const logs = Math.max(10, Math.floor((width + depth) * 1.15));
      for (let i = 0; i < logs; i++) {
        const a = (i / logs) * Math.PI * 2;
        const spike = buildDetailedStumpGeo(seed + i * 7);
        const m = new THREE.Mesh(spike, woodMat);
        m.position.set(Math.cos(a) * width * 0.44, -0.15, Math.sin(a) * depth * 0.44);
        m.scale.set(0.65, 0.75 + rng() * 0.9, 0.65);
        m.rotation.set(Math.sin(a) * 0.42, a, -Math.cos(a) * 0.42);
        m.castShadow = true;
        group.add(m);
        disposables.push(spike);
      }
      addRubbleRing(12, width * 0.75, depth * 0.75, 0.5, 1.1);
      addEmberFloor(Math.min(width, depth) * 0.28);
      break;
    }

    case 'tent': {
      for (let i = 0; i < 4; i++) {
        add(buildDualFaceTimberVariant(2), woodMat, (rng() - 0.5) * width * 0.5, 0.32, (rng() - 0.5) * depth * 0.5, (rng() - 0.5) * 0.4, rng() * 3.1, 0.28 + rng() * 0.45);
      }
      for (let i = 0; i < 6; i++) {
        add(buildClothTatterGeo(seed + i * 17), clothMat, (rng() - 0.5) * width * 0.65, 0.12 + i * 0.04, (rng() - 0.5) * depth * 0.65, (rng() - 0.5) * 0.2, rng() * Math.PI * 2, (rng() - 0.5) * 0.18, false);
      }
      addEmberFloor(Math.min(width, depth) * 0.22);
      break;
    }

    case 'tombstone': {
      const plinth = new THREE.BoxGeometry(Math.max(0.62, width * 0.9), 0.72, Math.max(0.28, depth * 0.9));
      plinth.translate(0, 0.04, 0);
      paintColors(plinth, (_x, y) => (y > 0.24 ? [0.46, 0.45, 0.42] : [0.24, 0.25, 0.23]));
      add(plinth, stoneMat);
      add(buildDualFaceStoneVariant(0), stoneMat, 0.38, 0.22, 0.48, 0.32, 0.6, 0.85);
      addRubbleRing(6, 1.7, 1.7, 0.28, 0.52);
      break;
    }

    case 'lantern': {
      add(buildTwistedMetalGeo(seed), metalMat, 0, 0.65, 0.38, 0.1, 0, 0.95);
      addEmberFloor(0.9);
      break;
    }

    case 'wagon': {
      const wheel = new THREE.TorusGeometry(0.55, 0.06, 6, 12);
      add(wheel, woodMat, -0.7, 0.25, 0.25, Math.PI * 0.42, 0.35, 0.12);
      disposables.push(timberGeo);
      for (let i = 0; i < 6; i++) {
        const m = new THREE.Mesh(timberGeo, woodMat);
        m.scale.set(0.85 + rng() * 0.4, 0.9, 0.9);
        m.position.set((rng() - 0.5) * width * 0.8, 0.15 + rng() * 0.25, (rng() - 0.5) * depth * 0.8);
        m.rotation.set((rng() - 0.5) * 0.35, rng() * 3.1, (rng() - 0.5) * 0.28);
        m.castShadow = true;
        group.add(m);
      }
      break;
    }

    case 'well': {
      const curb = new THREE.CylinderGeometry(width * 0.48, width * 0.52, 1.5, 10, 2, true);
      curb.translate(0, -0.05, 0);
      paintColors(curb, (_x, y) => (y > 0.4 ? [0.44, 0.42, 0.39] : [0.25, 0.25, 0.23]));
      add(curb, stoneMat);
      add(buildDualFaceTimberVariant(0), woodMat, 0.3, 0.72, 0, 0.12, 0.5, 0.22);
      addRubbleRing(12, width * 0.9, depth * 0.9, 0.42, 0.9);
      break;
    }

    case 'stilt':
    case 'bridge': {
      for (const sx of [-1, 0, 1]) {
        for (const sz of [-1, 1]) {
          add(buildDetailedStumpGeo(seed + sx * 13 + sz * 5), woodMat, sx * width * 0.36, -0.5, sz * depth * 0.36, rng() * 0.2 - 0.1, rng() * 3.1, rng() * 0.2 - 0.1);
        }
      }
      disposables.push(timberGeo);
      for (let i = 0; i < 8; i++) {
        const m = new THREE.Mesh(timberGeo, woodMat);
        m.scale.set(0.95 + rng() * 0.65, 1.0, 1.1);
        m.position.set((rng() - 0.5) * width * 0.75, 0.22 + rng() * 0.35, (rng() - 0.5) * depth * 0.65);
        m.rotation.set((rng() - 0.5) * 0.32, rng() * 3.1, (rng() - 0.5) * 0.22);
        m.castShadow = true;
        group.add(m);
      }
      break;
    }

    case 'chapel': {
      const wBack = makeArticulatedWall(width, 0.58, wallHeight * 1.14);
      wBack.position.set(0, 0, -depth * 0.5 + 0.25);
      group.add(wBack);
      const wFL = makeArticulatedWall(width * 0.38, 0.52, wallHeight * 0.85);
      wFL.position.set(-width * 0.31, 0, depth * 0.5 - 0.25);
      group.add(wFL);
      const wFR = makeArticulatedWall(width * 0.32, 0.52, wallHeight * 0.72);
      wFR.position.set(width * 0.34, 0, depth * 0.5 - 0.25);
      group.add(wFR);
      const wL = makeArticulatedWall(depth, 0.48, wallHeight * 0.78);
      wL.position.set(-width * 0.5 + 0.24, 0, 0);
      wL.rotation.y = Math.PI / 2;
      group.add(wL);
      const wR = makeArticulatedWall(depth, 0.48, wallHeight * 0.62);
      wR.position.set(width * 0.5 - 0.24, 0, 0);
      wR.rotation.y = Math.PI / 2;
      group.add(wR);
      add(buildTwistedMetalGeo(seed + 41), metalMat, 0.4, 0.45, -1.2, 0.2, 0.7, 0.25);
      disposables.push(timberGeo);
      for (let i = 0; i < 10; i++) {
        const m = new THREE.Mesh(timberGeo, woodMat);
        m.scale.set(depth * 0.22 + rng() * 0.6, 1.1, 1.0);
        m.position.set((i / 9 - 0.5) * width * 0.8, 0.8 + rng() * 1.2, (rng() - 0.5) * depth * 0.45);
        m.rotation.set((i % 2 === 0 ? 1 : -1) * (0.45 + rng() * 0.35), Math.PI / 2 + (rng() - 0.5) * 0.35, (rng() - 0.5) * 0.25);
        m.castShadow = true;
        group.add(m);
      }
      addRubbleRing(32, width * 0.92, depth * 0.92, 0.7, 1.7);
      addEmberFloor(Math.min(width, depth) * 0.42);
      break;
    }

    case 'rock': {
      add(buildDualFaceStoneVariant(0), stoneMat, 0, 0.15, 0, 0.1, rng() * 3.1, -0.08);
      addRubbleRing(10, width * 0.95, depth * 0.95, 0.42, 0.95);
      break;
    }

    case 'stall': {
      for (let i = 0; i < 5; i++) {
        add(buildDualFaceTimberVariant(1), woodMat, (rng() - 0.5) * width * 0.7, 0.28, (rng() - 0.5) * depth * 0.6, (rng() - 0.5) * 0.4, rng() * 3.1, 0.3 + rng() * 0.35);
      }
      add(buildClothTatterGeo(seed + 5), clothMat, 0, 0.22, 0.2, 0.15, rng() * 2, -0.1, false);
      addEmberFloor(Math.min(width, depth) * 0.25);
      break;
    }

    case 'cabin':
    case 'masonry':
    default: {
      const wf = makeArticulatedWall(width, 0.48, wallHeight * 0.74);
      wf.position.set(0, 0, depth * 0.5 - 0.22);
      group.add(wf);
      const wb = makeArticulatedWall(width, 0.48, wallHeight * 0.92);
      wb.position.set(0, 0, -depth * 0.5 + 0.22);
      group.add(wb);
      const wl = makeArticulatedWall(depth, 0.48, wallHeight * 0.80);
      wl.position.set(-width * 0.5 + 0.22, 0, 0);
      wl.rotation.y = Math.PI / 2;
      group.add(wl);
      const wr = makeArticulatedWall(depth, 0.48, wallHeight * 0.64);
      wr.position.set(width * 0.5 - 0.22, 0, 0);
      wr.rotation.y = Math.PI / 2;
      group.add(wr);

      if (archetype === 'cabin') {
        const ch = makeArticulatedWall(1.38, 1.15, wallHeight * 1.42);
        ch.position.set(width * 0.32, 0, -depth * 0.32);
        group.add(ch);
        // Exposed broken timber wall studs protruding inside cabin walls!
        for (let s = 0; s < 6; s++) {
          const sx = (s / 5 - 0.5) * width * 0.82;
          const stud = new THREE.BoxGeometry(0.11, wallHeight * (0.45 + rng() * 0.48), 0.11);
          stud.translate(0, wallHeight * 0.22, 0);
          paintColors(stud, (_x, y) => (y > wallHeight * 0.32 ? [0.52, 0.40, 0.28] : [0.23, 0.17, 0.13]));
          add(stud, woodMat, sx, 0, -depth * 0.5 + 0.42, (rng() - 0.5) * 0.18, 0, (rng() - 0.5) * 0.24);
        }
      }
      disposables.push(timberGeo);
      for (let i = 0; i < 9; i++) {
        const m = new THREE.Mesh(timberGeo, woodMat);
        const sx = (depth * 0.42 + rng() * 1.2) / 1.95;
        m.scale.set(sx, 1.15, 1.05);
        const side = i % 2 === 0 ? 1 : -1;
        m.position.set((i / 8 - 0.5) * width * 0.82, 0.82 + rng() * 1.2, side * (0.35 + rng() * depth * 0.16));
        m.rotation.set(side * (0.42 + rng() * 0.36), Math.PI / 2 + (rng() - 0.5) * 0.35, (rng() - 0.5) * 0.28);
        m.castShadow = true;
        group.add(m);
      }
      addRubbleRing(24, width * 0.92, depth * 0.92, 0.65, 1.6);
      addEmberFloor(Math.min(width, depth) * 0.36);
      break;
    }
  }

  return { group, disposables };
}
