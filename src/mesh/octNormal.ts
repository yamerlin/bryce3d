/**
 * Unit normals packed into one 24-bit integer (octahedral map, 12 bits per axis). The
 * integer is exact in a Float32, so the ray tracer reads it straight from a data texture.
 */
const STEPS = 4095;

export function encodeNormal(x: number, y: number, z: number): number {
  const s = Math.abs(x) + Math.abs(y) + Math.abs(z);
  if (!(s > 0) || !Number.isFinite(s)) return encodeNormal(0, 1, 0);
  let u = x / s;
  let v = y / s;
  if (z < 0) {
    const a = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1);
    v = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1);
    u = a;
  }
  return Math.round((u * 0.5 + 0.5) * STEPS) * 4096 + Math.round((v * 0.5 + 0.5) * STEPS);
}

export function decodeNormal(code: number): [number, number, number] {
  let x = (Math.floor(code / 4096) / STEPS) * 2 - 1;
  let y = ((code % 4096) / STEPS) * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const a = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1);
    y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
    x = a;
  }
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}
