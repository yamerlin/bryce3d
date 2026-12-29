/**
 * Triangle soup (what the model loaders give) -> MeshData: fitted to the canonical cube,
 * cleaned of broken triangles, welded, with smooth or creased normals.
 */
import type { MeshData, Vec3 } from '@/core/types';
import { encodeNormal } from './octNormal';

/** Largest single model, and largest total of distinct models in one scene. */
export const MAX_MODEL_TRIANGLES = 500_000;
export const MAX_SCENE_TRIANGLES = 1_500_000;

/** Faces meeting at less than this angle are smoothed together when a file has no normals. */
const CREASE_COS = Math.cos((40 * Math.PI) / 180);
/** Positions snap to this grid (2^20 steps per unit) so equal corners weld exactly. */
const GRID = 2 ** 20;
const SPAN = 2 ** 22;

export const triangleCount = (m: MeshData): number => m.indices.length / 3;

export interface BuiltMesh {
  mesh: MeshData;
  /** Half-extents of the model in file units: its natural proportions. */
  halfExtents: Vec3;
}

/** One id per distinct position of a triangle soup. */
function weldPositions(p: Float32Array): { ids: Uint32Array; count: number } {
  const n = p.length / 3;
  const ids = new Uint32Array(n);
  const xy = new Map<number, number>();
  const xyz = new Map<number, number>();
  const q = (v: number) => Math.round(v * GRID) + SPAN / 2;
  for (let i = 0; i < n; i++) {
    const k = q(p[i * 3]) * SPAN + q(p[i * 3 + 1]);
    let a = xy.get(k);
    if (a === undefined) xy.set(k, (a = xy.size));
    const k2 = a * SPAN + q(p[i * 3 + 2]);
    let b = xyz.get(k2);
    if (b === undefined) xyz.set(k2, (b = xyz.size));
    ids[i] = b;
  }
  return { ids, count: xyz.size };
}

/** True when every edge is shared by exactly two triangles that wind consistently. */
export function isClosed(ids: Uint32Array, vertexCount: number): boolean {
  if (!ids.length || ids.length % 6) return false;
  const half = ids.length / 2;
  const fwd = new Float64Array(half);
  const back = new Float64Array(half);
  let f = 0;
  let b = 0;
  for (let i = 0; i < ids.length; i++) {
    const u = ids[i];
    const v = ids[i % 3 === 2 ? i - 2 : i + 1];
    if (u < v) {
      if (f === half) return false;
      fwd[f++] = u * vertexCount + v;
    } else {
      if (b === half) return false;
      back[b++] = v * vertexCount + u;
    }
  }
  fwd.sort();
  back.sort();
  for (let i = 0; i < half; i++) if (fwd[i] !== back[i] || (i && fwd[i] === fwd[i - 1])) return false;
  return true;
}

/** Corner normals averaged over the neighbouring faces within the crease angle (area weighted). */
function creasedNormals(faces: Float32Array, ids: Uint32Array, count: number): Float32Array {
  const start = new Uint32Array(count + 1);
  for (let i = 0; i < ids.length; i++) start[ids[i] + 1]++;
  for (let i = 0; i < count; i++) start[i + 1] += start[i];
  const fill = start.slice();
  const around = new Uint32Array(ids.length);
  for (let i = 0; i < ids.length; i++) around[fill[ids[i]]++] = Math.floor(i / 3);
  const len = new Float32Array(faces.length / 3);
  for (let t = 0; t < len.length; t++) len[t] = Math.hypot(faces[t * 3], faces[t * 3 + 1], faces[t * 3 + 2]);
  const out = new Float32Array(ids.length * 3);
  for (let i = 0; i < ids.length; i++) {
    const t = Math.floor(i / 3);
    const s = start[ids[i]];
    // A hub shared by hundreds of faces (a cap's center) stays flat instead of costing n^2.
    const e = start[ids[i] + 1] - s > 256 ? s : start[ids[i] + 1];
    let [x, y, z] = [faces[t * 3], faces[t * 3 + 1], faces[t * 3 + 2]];
    for (let k = s; k < e; k++) {
      const o = around[k];
      if (o === t) continue;
      const dot = faces[t * 3] * faces[o * 3] + faces[t * 3 + 1] * faces[o * 3 + 1] + faces[t * 3 + 2] * faces[o * 3 + 2];
      if (dot < CREASE_COS * len[t] * len[o]) continue;
      x += faces[o * 3];
      y += faces[o * 3 + 1];
      z += faces[o * 3 + 2];
    }
    out.set([x, y, z], i * 3);
  }
  return out;
}

/**
 * Build a mesh from corner positions (9 numbers per triangle) and optional corner normals.
 * Throws a readable Error when there is nothing usable or too much of it.
 */
export function buildMesh(corners: Float32Array, normals: Float32Array | null, source?: string): BuiltMesh {
  const total = Math.floor(corners.length / 9);
  if (total > MAX_MODEL_TRIANGLES) {
    throw new Error(`the model has ${total.toLocaleString('en-US')} triangles; the limit is ${MAX_MODEL_TRIANGLES.toLocaleString('en-US')}. Simplify it first (e.g. Blender's Decimate).`);
  }
  // Keep finite triangles only, and measure them.
  const good: number[] = [];
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let t = 0; t < total; t++) {
    let ok = true;
    for (let i = t * 9; i < t * 9 + 9; i++) if (!Number.isFinite(corners[i])) ok = false;
    if (!ok) continue;
    good.push(t);
    for (let i = 0; i < 9; i++) {
      const v = corners[t * 9 + i];
      if (v < min[i % 3]) min[i % 3] = v;
      if (v > max[i % 3]) max[i % 3] = v;
    }
  }
  const half = [0, 1, 2].map((k) => (max[k] - min[k]) / 2);
  const largest = Math.max(...half);
  if (!good.length || !(largest > 0) || !Number.isFinite(largest)) throw new Error('it contains no triangles.');
  const center = [0, 1, 2].map((k) => (max[k] + min[k]) / 2);
  const size = half.map((h) => Math.max(h, largest * 1e-3)) as Vec3;

  // Fit to [-1, 1]^3 and drop triangles that collapse on the welding grid.
  const fitted = new Float32Array(good.length * 9);
  good.forEach((t, g) => {
    for (let i = 0; i < 9; i++) fitted[g * 9 + i] = Math.round(((corners[t * 9 + i] - center[i % 3]) / size[i % 3]) * GRID) / GRID;
  });
  const all = weldPositions(fitted);
  const keep: number[] = [];
  for (let g = 0; g < good.length; g++) {
    const [a, b, c] = [all.ids[g * 3], all.ids[g * 3 + 1], all.ids[g * 3 + 2]];
    if (a !== b && b !== c && a !== c) keep.push(g);
  }
  if (!keep.length) throw new Error('it contains no usable triangles.');

  // Face normals in file space (length = twice the area), welded ids, file normals.
  const n = keep.length;
  const pos = new Float32Array(n * 9);
  const ids = new Uint32Array(n * 3);
  const faces = new Float32Array(n * 3);
  let fileNormals = normals && normals.length >= total * 9 ? new Float32Array(n * 9) : null;
  let volume = 0;
  keep.forEach((g, k) => {
    pos.set(fitted.subarray(g * 9, g * 9 + 9), k * 9);
    ids.set(all.ids.subarray(g * 3, g * 3 + 3), k * 3);
    const src = good[g] * 9;
    if (fileNormals) fileNormals.set(normals!.subarray(src, src + 9), k * 9);
    const p = (c: number, i: number) => pos[k * 9 + c * 3 + i] * size[i];
    const u = [0, 1, 2].map((i) => p(1, i) - p(0, i));
    const v = [0, 1, 2].map((i) => p(2, i) - p(0, i));
    const f = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    faces.set(f, k * 3);
    volume += f[0] * p(0, 0) + f[1] * p(0, 1) + f[2] * p(0, 2);
  });
  if (fileNormals && !fileNormals.some((v) => v !== 0)) fileNormals = null;
  const closed = isClosed(ids, all.count);
  const corner = fileNormals ?? creasedNormals(faces, ids, all.count);

  // One vertex per distinct (position, normal). A closed model turned inside out is flipped,
  // so glass knows which side is inside.
  const order = closed && volume < 0 ? [0, 2, 1] : [0, 1, 2];
  const sign = order[1] === 2 && !fileNormals ? -1 : 1;
  const verts = new Map<number, number>();
  const indices = new Uint32Array(n * 3);
  const outPos: number[] = [];
  const outNormals: number[] = [];
  for (let k = 0; k < n; k++) {
    for (let c = 0; c < 3; c++) {
      const i = k * 3 + order[c];
      let [x, y, z] = [corner[i * 3], corner[i * 3 + 1], corner[i * 3 + 2]];
      if (!(Math.hypot(x, y, z) > 0)) [x, y, z] = [faces[k * 3], faces[k * 3 + 1], faces[k * 3 + 2]];
      // Normals transform by the inverse transpose of the fit.
      const code = encodeNormal(x * size[0] * sign, y * size[1] * sign, z * size[2] * sign);
      const key = ids[i] * 2 ** 24 + code;
      let v = verts.get(key);
      if (v === undefined) {
        verts.set(key, (v = verts.size));
        outPos.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        outNormals.push(code);
      }
      indices[k * 3 + c] = v;
    }
  }
  const mesh: MeshData = { positions: new Float32Array(outPos), normals: new Uint32Array(outNormals), indices, closed, proportions: size.map((s) => s / largest) as Vec3 };
  if (source) mesh.source = source.slice(0, 120);
  return { mesh, halfExtents: size };
}

/** Validate mesh data from a file. Null when it is damaged. */
export function normalizeMesh(raw: unknown): MeshData | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Partial<MeshData>;
  const { positions, normals, indices } = r;
  if (!(positions instanceof Float32Array) || !(normals instanceof Uint32Array) || !(indices instanceof Uint32Array)) return null;
  const count = normals.length;
  if (!count || positions.length !== count * 3 || !indices.length || indices.length % 3 || indices.length / 3 > MAX_MODEL_TRIANGLES) return null;
  for (let i = 0; i < positions.length; i++) if (!(Math.abs(positions[i]) <= 1.0001)) return null;
  for (let i = 0; i < count; i++) if (normals[i] >= 2 ** 24) return null;
  for (let i = 0; i < indices.length; i++) if (indices[i] >= count) return null;
  const pr = Array.isArray(r.proportions) && r.proportions.length === 3 && r.proportions.every((v) => typeof v === 'number' && v > 0 && v <= 1) ? r.proportions : [1, 1, 1];
  const out: MeshData = { positions, normals, indices, closed: r.closed === true, proportions: [pr[0], pr[1], pr[2]] };
  if (typeof r.source === 'string') out.source = r.source.slice(0, 120);
  return out;
}
