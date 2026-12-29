/** Ray / imported-model intersection: BVH traversal over the texels written by meshBvh.ts. */
import { MESH_STACK, MESH_TEX_WIDTH } from '../meshBvh';

export const MESH_GLSL = /* glsl */ `
uniform sampler2D uMesh;

vec4 meshFetch(int i) { return texelFetch(uMesh, ivec2(i % ${MESH_TEX_WIDTH}, i / ${MESH_TEX_WIDTH}), 0); }

vec3 meshNormal(float code) {
  vec2 e = vec2(floor(code / 4096.0), mod(code, 4096.0)) / 4095.0 * 2.0 - 1.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return normalize(n);
}

// n = geometric normal (from the winding), sn = interpolated shading normal on the same side.
// anyHit stops at the first triangle found (shadow rays).
float hitMesh(vec3 ro, vec3 rd, float tmin, float tmax, vec4 p0, bool anyHit, out vec3 n, out vec3 sn) {
  n = vec3(0.0, 1.0, 0.0);
  sn = n;
  vec2 iv = boxHit(ro, rd, vec3(-1.0001), vec3(1.0001));
  float start = max(iv.x, tmin);
  float end = min(iv.y, tmax);
  if (start > end) return INF;
  // Work from the box with a unit direction: triangle tests stay precise for tiny, huge or far models.
  float len = length(rd);
  vec3 d = rd / len;
  vec3 o = ro + rd * start;
  vec3 inv = safeInv(d);
  float best = (end - start) * len + 1e-4;
  int nodes = int(p0.x);
  int tris = int(p0.y);
  int hitTri = -1;
  vec2 bary = vec2(0.0);
  int stack[${MESH_STACK}];
  int sp = 0;
  int cur = 0;
  for (int it = 0; it < 4096; it++) {
    bool pop = true;
    if (cur >= 0) {
      int at = nodes + cur * 4;
      vec4 a0 = meshFetch(at);
      vec4 a1 = meshFetch(at + 1);
      vec4 b0 = meshFetch(at + 2);
      vec4 b1 = meshFetch(at + 3);
      vec3 u = (a0.xyz - o) * inv;
      vec3 v = (a1.xyz - o) * inv;
      vec3 lo = min(u, v);
      vec3 hi = max(u, v);
      float na = max(max(lo.x, lo.y), max(lo.z, 0.0));
      bool ha = na <= min(min(hi.x, hi.y), min(hi.z, best));
      u = (b0.xyz - o) * inv;
      v = (b1.xyz - o) * inv;
      lo = min(u, v);
      hi = max(u, v);
      float nb = max(max(lo.x, lo.y), max(lo.z, 0.0));
      bool hb = nb <= min(min(hi.x, hi.y), min(hi.z, best)) && b0.x <= b1.x;
      int ra = int(a0.w);
      int rb = int(b0.w);
      if (ha && hb) {
        bool aFirst = na <= nb;
        if (sp < ${MESH_STACK}) stack[sp++] = aFirst ? rb : ra;
        cur = aFirst ? ra : rb;
        pop = false;
      } else if (ha || hb) {
        cur = ha ? ra : rb;
        pop = false;
      }
    } else {
      int first = (-cur) / 8;
      int count = (-cur) % 8;
      for (int k = 0; k < count; k++) {
        int at = tris + (first + k) * 3;
        vec3 v0 = meshFetch(at).xyz;
        vec3 e1 = meshFetch(at + 1).xyz - v0;
        vec3 e2 = meshFetch(at + 2).xyz - v0;
        vec3 p = cross(d, e2);
        float det = dot(e1, p);
        if (abs(det) < 1e-18) continue;
        vec3 s = o - v0;
        float bu = dot(s, p) / det;
        vec3 q = cross(s, e1);
        float bv = dot(d, q) / det;
        float t = dot(e2, q) / det;
        // The small tolerance closes the seam between neighbouring triangles.
        if (bu < -1e-5 || bv < -1e-5 || bu + bv > 1.00001 || t < 0.0 || t >= best) continue;
        best = t;
        hitTri = at;
        bary = vec2(bu, bv);
      }
      if (anyHit && hitTri >= 0) break;
    }
    if (pop) {
      if (sp == 0) break;
      cur = stack[--sp];
    }
  }
  if (hitTri < 0) return INF;
  vec4 v0 = meshFetch(hitTri);
  vec4 v1 = meshFetch(hitTri + 1);
  vec4 v2 = meshFetch(hitTri + 2);
  n = normalize(cross(v1.xyz - v0.xyz, v2.xyz - v0.xyz));
  sn = meshNormal(v0.w) * (1.0 - bary.x - bary.y) + meshNormal(v1.w) * bary.x + meshNormal(v2.w) * bary.y;
  if (dot(sn, sn) < 1e-8) sn = n;
  if (dot(sn, n) < 0.0) sn = -sn;
  return start + best / len;
}
`;
