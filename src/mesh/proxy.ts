/**
 * Light stand-ins for the editor: heavy models are simplified (vertex clustering) for the
 * wireframe and for picking, so hovering a million-triangle model stays instant.
 */
import type { MeshData } from '@/core/types';

export const PROXY_TRIANGLES = 8000;
const GRIDS = [96, 64, 48, 32, 24, 16, 10];

export interface MeshProxy {
  positions: Float32Array;
  indices: Uint32Array;
}

function cluster(m: MeshData, grid: number): MeshProxy {
  const cells = new Map<number, number>();
  const n = m.positions.length / 3;
  const of = new Uint32Array(n);
  const sum: number[] = [];
  const count: number[] = [];
  const cell = (v: number) => Math.min(grid - 1, Math.max(0, Math.floor((v * 0.5 + 0.5) * grid)));
  for (let i = 0; i < n; i++) {
    const [x, y, z] = [m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2]];
    const key = (cell(x) * grid + cell(y)) * grid + cell(z);
    let c = cells.get(key);
    if (c === undefined) {
      cells.set(key, (c = cells.size));
      sum.push(0, 0, 0);
      count.push(0);
    }
    of[i] = c;
    sum[c * 3] += x;
    sum[c * 3 + 1] += y;
    sum[c * 3 + 2] += z;
    count[c]++;
  }
  const seen = new Set<number>();
  const indices: number[] = [];
  const k = cells.size;
  for (let t = 0; t < m.indices.length; t += 3) {
    const [a, b, c] = [of[m.indices[t]], of[m.indices[t + 1]], of[m.indices[t + 2]]];
    if (a === b || b === c || a === c) continue;
    const lo = Math.min(a, b, c);
    const hi = Math.max(a, b, c);
    const key = (lo * k + (a + b + c - lo - hi)) * k + hi;
    if (seen.has(key)) continue;
    seen.add(key);
    indices.push(a, b, c);
  }
  return { positions: Float32Array.from(sum, (v, i) => v / count[Math.floor(i / 3)]), indices: new Uint32Array(indices) };
}

const proxies = new WeakMap<MeshData, MeshProxy>();

export function meshProxy(m: MeshData): MeshProxy {
  const hit = proxies.get(m);
  if (hit) return hit;
  let out: MeshProxy = m;
  if (m.indices.length / 3 > PROXY_TRIANGLES) {
    for (const g of GRIDS) {
      out = cluster(m, g);
      if (out.indices.length / 3 <= PROXY_TRIANGLES) break;
    }
    if (!out.indices.length) out = m;
  }
  proxies.set(m, out);
  return out;
}

/** Line segments of the model's edges; diagonals of flat faces are left out, so quads read as quads. */
export function meshWire(m: MeshData): Float32Array {
  const { positions: p, indices } = meshProxy(m);
  const weld = new Map<string, number>();
  const id = (v: number) => {
    const key = `${p[v * 3]},${p[v * 3 + 1]},${p[v * 3 + 2]}`;
    let w = weld.get(key);
    if (w === undefined) weld.set(key, (w = v));
    return w;
  };
  const size = p.length / 3;
  const edges = new Map<number, { a: number; b: number; n: number[]; faces: number; flat: boolean }>();
  for (let t = 0; t < indices.length; t += 3) {
    const v = [id(indices[t]), id(indices[t + 1]), id(indices[t + 2])];
    const d = (i: number, j: number, k: number) => p[v[i] * 3 + k] - p[v[j] * 3 + k];
    const n = [d(1, 0, 1) * d(2, 0, 2) - d(1, 0, 2) * d(2, 0, 1), d(1, 0, 2) * d(2, 0, 0) - d(1, 0, 0) * d(2, 0, 2), d(1, 0, 0) * d(2, 0, 1) - d(1, 0, 1) * d(2, 0, 0)];
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    for (let e = 0; e < 3; e++) {
      const a = Math.min(v[e], v[(e + 1) % 3]);
      const b = Math.max(v[e], v[(e + 1) % 3]);
      const unit = n.map((x) => x / l);
      const old = edges.get(a * size + b);
      if (!old) edges.set(a * size + b, { a, b, n: unit, faces: 1, flat: false });
      else {
        old.faces++;
        old.flat = old.faces === 2 && Math.abs(old.n[0] * unit[0] + old.n[1] * unit[1] + old.n[2] * unit[2]) > 0.99995;
      }
    }
  }
  const out: number[] = [];
  for (const { a, b, flat } of edges.values()) {
    if (!flat) out.push(p[a * 3], p[a * 3 + 1], p[a * 3 + 2], p[b * 3], p[b * 3 + 1], p[b * 3 + 2]);
  }
  return new Float32Array(out);
}
