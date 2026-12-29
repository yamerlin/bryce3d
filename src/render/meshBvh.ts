/**
 * Model geometry for the GPU (pure): a binary bounding volume hierarchy (binned SAH) and the
 * triangles in leaf order, as RGBA32F texels.
 *
 * Node (4 texels): child A min + ref, child A max, child B min + ref, child B max.
 *   ref >= 0: node index; ref < 0: leaf, -ref = first triangle * 8 + triangle count.
 * Triangle (3 texels): corner position + packed normal (mesh/octNormal.ts).
 * Surface (2 texels per triangle, only for models with parts): uv0, uv1; uv2, part,
 *   distance from the first surface record to the painted colors / 2 (0 = none).
 * Painted colors (1 texel per triangle, only for models that have them): 0xrrggbb of each corner.
 */
import type { MeshData } from '@/core/types';

export const MESH_TEX_WIDTH = 2048;
/** Depth bound of the tree = size of the shader's traversal stack. */
export const MESH_STACK = 32;
const LEAF = 4;
const BINS = 12;
/** Boxes are grown a little so rounding on the GPU never loses a hit. */
const PAD = 1e-5;

export interface PreparedMesh {
  /** Whole rows of MESH_TEX_WIDTH texels. */
  data: Float32Array;
  rows: number;
  /** Texel (from the start of the mesh) where triangles begin. */
  triangleOffset: number;
  /** Texel where the surface records begin, or -1. */
  surfaceOffset: number;
}

const cache = new WeakMap<MeshData, PreparedMesh>();

export function prepareMesh(m: MeshData): PreparedMesh {
  const hit = cache.get(m);
  if (hit) return hit;
  const { positions: p, indices, normals } = m;
  const n = indices.length / 3;
  const box = new Float32Array(n * 6);
  const mid = new Float32Array(n * 3);
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < 3; k++) {
      const a = p[indices[t * 3] * 3 + k];
      const b = p[indices[t * 3 + 1] * 3 + k];
      const c = p[indices[t * 3 + 2] * 3 + k];
      box[t * 6 + k] = Math.min(a, b, c);
      box[t * 6 + 3 + k] = Math.max(a, b, c);
      mid[t * 3 + k] = (box[t * 6 + k] + box[t * 6 + 3 + k]) / 2;
    }
  }
  const order = Uint32Array.from({ length: n }, (_, i) => i);
  const nodes: number[] = [];
  const empty = () => [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  const grow = (b: number[], t: number) => {
    for (let k = 0; k < 3; k++) {
      if (box[t * 6 + k] < b[k]) b[k] = box[t * 6 + k];
      if (box[t * 6 + 3 + k] > b[3 + k]) b[3 + k] = box[t * 6 + 3 + k];
    }
  };
  const merge = (b: number[], o: number[]) => {
    for (let k = 0; k < 3; k++) {
      b[k] = Math.min(b[k], o[k]);
      b[3 + k] = Math.max(b[3 + k], o[3 + k]);
    }
  };
  const area = (b: number[]) => {
    const [x, y, z] = [b[3] - b[0], b[4] - b[1], b[5] - b[2]];
    return x < 0 ? 0 : x * y + y * z + z * x;
  };

  /** Reorder [start, end) and return the split position. */
  const split = (start: number, end: number, depth: number): number => {
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let i = start; i < end; i++) {
      for (let k = 0; k < 3; k++) {
        const v = mid[order[i] * 3 + k];
        if (v < lo[k]) lo[k] = v;
        if (v > hi[k]) hi[k] = v;
      }
    }
    // Uneven splits are only allowed while a balanced rest still fits the traversal stack.
    if (depth + 1 + Math.ceil(Math.log2((end - start) / LEAF)) < MESH_STACK - 1) {
      let best = Infinity;
      let axis = -1;
      let cut = 0;
      for (let k = 0; k < 3; k++) {
        const w = hi[k] - lo[k];
        if (!(w > 1e-9)) continue;
        const count = new Array<number>(BINS).fill(0);
        const bounds = Array.from({ length: BINS }, empty);
        for (let i = start; i < end; i++) {
          const b = Math.min(BINS - 1, Math.floor(((mid[order[i] * 3 + k] - lo[k]) / w) * BINS));
          count[b]++;
          grow(bounds[b], order[i]);
        }
        const right = new Array<number>(BINS).fill(0);
        const acc = empty();
        let c = 0;
        for (let b = BINS - 1; b > 0; b--) {
          merge(acc, bounds[b]);
          c += count[b];
          right[b] = area(acc) * c;
        }
        const left = empty();
        c = 0;
        for (let b = 0; b < BINS - 1; b++) {
          merge(left, bounds[b]);
          c += count[b];
          const cost = area(left) * c + right[b + 1];
          if (c > 0 && c < end - start && cost < best) {
            best = cost;
            axis = k;
            cut = b;
          }
        }
      }
      if (axis >= 0) {
        const w = hi[axis] - lo[axis];
        let i = start;
        let j = end - 1;
        while (i <= j) {
          if (Math.min(BINS - 1, Math.floor(((mid[order[i] * 3 + axis] - lo[axis]) / w) * BINS)) <= cut) i++;
          else {
            const x = order[i];
            order[i] = order[j];
            order[j--] = x;
          }
        }
        return i;
      }
    }
    const axis = [0, 1, 2].reduce((a, k) => (hi[k] - lo[k] > hi[a] - lo[a] ? k : a), 0);
    order.subarray(start, end).sort((a, b) => mid[a * 3 + axis] - mid[b * 3 + axis]);
    return (start + end) >> 1;
  };

  const build = (start: number, end: number, depth: number): { ref: number; box: number[] } => {
    if (end - start <= LEAF) {
      const b = empty();
      for (let i = start; i < end; i++) grow(b, order[i]);
      return { ref: -(start * 8 + (end - start)), box: b };
    }
    const at = nodes.length;
    for (let i = 0; i < 16; i++) nodes.push(0);
    const s = split(start, end, depth);
    const a = build(start, s, depth + 1);
    const b = build(s, end, depth + 1);
    writeNode(at, a, b);
    merge(a.box, b.box);
    return { ref: at / 16, box: a.box };
  };
  const writeNode = (at: number, a: { ref: number; box: number[] }, b: { ref: number; box: number[] }) => {
    [a, b].forEach((c, i) => {
      for (let k = 0; k < 3; k++) {
        nodes[at + i * 8 + k] = c.box[k] - PAD;
        nodes[at + i * 8 + 4 + k] = c.box[3 + k] + PAD;
      }
      nodes[at + i * 8 + 3] = c.ref;
    });
  };
  const root = build(0, n, 0);
  if (root.ref < 0) {
    // A handful of triangles: one node whose second child can never be hit.
    for (let i = 0; i < 16; i++) nodes.push(0);
    writeNode(0, root, { ref: 0, box: [9, 9, 9, -9, -9, -9] });
  }

  const triangleOffset = nodes.length / 4;
  const surfaceOffset = m.parts ? triangleOffset + n * 3 : -1;
  const rows = Math.ceil((triangleOffset + n * (m.parts ? (m.colors ? 6 : 5) : 3)) / MESH_TEX_WIDTH);
  const data = new Float32Array(rows * MESH_TEX_WIDTH * 4);
  data.set(nodes);
  let w = nodes.length;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = indices[order[i] * 3 + c];
      data[w++] = p[v * 3];
      data[w++] = p[v * 3 + 1];
      data[w++] = p[v * 3 + 2];
      data[w++] = normals[v];
    }
  }
  if (m.parts) {
    const partOf = new Uint16Array(n);
    m.parts.forEach((p, i) => partOf.fill(i, p.start, p.start + p.count));
    for (let i = 0; i < n; i++, w += 8) {
      for (let c = 0; c < 3 && m.uvs; c++) {
        const v = indices[order[i] * 3 + c];
        data[w + c * 2] = m.uvs[v * 2];
        data[w + c * 2 + 1] = m.uvs[v * 2 + 1];
      }
      data[w + 6] = partOf[order[i]];
      data[w + 7] = m.colors ? n : 0;
    }
    for (let i = 0; i < n && m.colors; i++, w += 4) for (let c = 0; c < 3; c++) data[w + c] = m.colors[indices[order[i] * 3 + c]];
  }
  const out = { data, rows, triangleOffset, surfaceOffset };
  cache.set(m, out);
  return out;
}
