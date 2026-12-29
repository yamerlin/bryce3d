import { BufferGeometry, Float32BufferAttribute, Group, Mesh } from 'three';
import { strToU8, zipSync } from 'three/examples/jsm/libs/fflate.module.js';
import { afterEach, describe, expect, it } from 'vitest';
import { createObject } from '@/core/defaults';
import { defaultMaterial, sameDiffuse } from '@/core/materialUtils';
import { useStore } from '@/core/store';
import type { MeshData, MeshImage, Scene, Vec3 } from '@/core/types';
import { autosaveModelKeys, loadAutosave, writeAutosave } from '@/io/autosave';
import { modelKey } from '@/io/modelStore';
import { deserializeScene, deserializeSceneReport, serializeScene } from '@/io/serialize';
import { decodeSharePayload, encodeSharePayload } from '@/io/share';
import { buildMesh, normalizeMesh, triangleCount } from '@/mesh/build';
import { collectTriangles, readModel } from '@/mesh/modelFile';
import { imageType } from '@/mesh/images';
import { Companions, isOtherMap, mainModel, matchImages, unzip } from '@/mesh/package';
import { decodeNormal, encodeNormal } from '@/mesh/octNormal';
import { PROXY_TRIANGLES, meshProxy, meshWire } from '@/mesh/proxy';
import { OBJ, OBJ_FLAG, OBJ_TEXELS, TYPE_ID } from '@/render/layout';
import { MESH_STACK, prepareMesh } from '@/render/meshBvh';
import { packScene } from '@/render/pack';
import { emptyScene } from '@/scenes/defaultScene';
import { worldBounds } from '@/ui/edit/transformOps';

const bytes = (text: string) => new TextEncoder().encode(text).buffer as ArrayBuffer;

/** A 2 x 4 x 6 box standing on y = 0, as quads. */
const BOX_OBJ = `o Box
v 0 0 0\nv 2 0 0\nv 2 4 0\nv 0 4 0\nv 0 0 6\nv 2 0 6\nv 2 4 6\nv 0 4 6
f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 3 4 8 7\nf 2 3 7 6\nf 1 5 8 4\n`;

const BOX_FBX = `; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7400
}
Objects:  {
	Geometry: 100, "Geometry::Box", "Mesh" {
		Vertices: *24 {
			a: 0,0,0,2,0,0,2,4,0,0,4,0,0,0,6,2,0,6,2,4,6,0,4,6
		}
		PolygonVertexIndex: *24 {
			a: 3,2,1,-1,4,5,6,-8,0,1,5,-5,2,3,7,-7,1,2,6,-6,0,4,7,-4
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Box", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0
			P: "Lcl Scaling", "Lcl Scaling", "", "A",1,2,1
		}
	}
}
Connections:  {
	C: "OO",200,0
	C: "OO",100,200
}
`;

function sphereSoup(segments: number): Float32Array {
  const at = (i: number, j: number): Vec3 => {
    const a = (Math.PI * i) / segments;
    const b = (2 * Math.PI * (j % (2 * segments))) / (2 * segments);
    return i === 0 ? [0, 1, 0] : i === segments ? [0, -1, 0] : [Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)];
  };
  const out: number[] = [];
  for (let i = 0; i < segments; i++) for (let j = 0; j < 2 * segments; j++) out.push(...at(i, j), ...at(i, j + 1), ...at(i + 1, j), ...at(i, j + 1), ...at(i + 1, j + 1), ...at(i + 1, j));
  return new Float32Array(out);
}

type V = number[];
const sub = (a: V, b: V) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function hitTri(o: V, d: V, v0: V, v1: V, v2: V): number {
  const [e1, e2, s] = [sub(v1, v0), sub(v2, v0), sub(o, v0)];
  const p = cross(d, e2);
  const det = dot(e1, p);
  const q = cross(s, e1);
  const [u, v, t] = [dot(s, p) / det, dot(d, q) / det, dot(e2, q) / det];
  return u >= 0 && v >= 0 && u + v <= 1 && t >= 0 ? t : Infinity;
}

/** The shader's traversal, on the CPU. */
function trace(m: MeshData, o: V, d: V): { t: number; stack: number; tests: number } {
  const { data, triangleOffset } = prepareMesh(m);
  const texel = (i: number) => Array.from(data.subarray(i * 4, i * 4 + 4));
  const todo = [0];
  let [best, deepest, tests] = [Infinity, 0, 0];
  while (todo.length) {
    const cur = todo.pop()!;
    if (cur < 0) {
      for (let k = 0; k < -cur % 8; k++) {
        const at = triangleOffset + (Math.floor(-cur / 8) + k) * 3;
        best = Math.min(best, hitTri(o, d, texel(at), texel(at + 1), texel(at + 2)));
        tests++;
      }
      continue;
    }
    for (const side of [0, 2]) {
      const [lo, hi] = [texel(cur * 4 + side), texel(cur * 4 + side + 1)];
      if (lo[0] > hi[0]) continue;
      let [near, far] = [0, best];
      for (let k = 0; k < 3; k++) {
        const [a, b] = [(lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]];
        near = Math.max(near, Math.min(a, b));
        far = Math.min(far, Math.max(a, b));
      }
      if (near <= far) todo.push(lo[3]);
    }
    deepest = Math.max(deepest, todo.length);
  }
  return { t: best, stack: deepest, tests };
}

function modelScene(mesh: MeshData): Scene {
  const a = createObject('mesh', { name: 'Statue', mesh });
  const b = createObject('mesh', { name: 'Statue copy', mesh });
  return { ...emptyScene(), objects: [a, createObject('sphere'), b] };
}

afterEach(() => localStorage.clear());

describe('model files', () => {
  it.each([['box.obj', BOX_OBJ, [1, 2, 3]], ['box.fbx', BOX_FBX, [1, 4, 3]]] as const)('reads %s, fitted to the cube with its proportions', async (name, text, half) => {
    const { mesh, halfExtents } = await readModel(name, bytes(text));
    halfExtents.forEach((h, i) => expect(h).toBeCloseTo(half[i], 5));
    expect(triangleCount(mesh)).toBe(12);
    expect(mesh.positions.length / 3).toBe(24); // 8 corners x 3 hard-edged normals
    expect(Math.max(...mesh.positions)).toBe(1);
    expect(Math.min(...mesh.positions)).toBe(-1);
    expect(mesh.closed).toBe(true);
    expect(mesh.source).toBe(name);
    expect(meshWire(mesh).length / 6).toBe(12); // quads: no diagonals
    // Normals point away from the center.
    for (let i = 0; i < mesh.normals.length; i++) expect(dot(decodeNormal(mesh.normals[i]), Array.from(mesh.positions.subarray(i * 3, i * 3 + 3)))).toBeGreaterThan(0.5);
  });

  it('explains files without geometry', async () => {
    await expect(readModel('empty.obj', bytes('# nothing\n'))).rejects.toThrow('no triangles');
    await expect(readModel('bad.fbx', bytes('not an fbx'))).rejects.toThrow();
  });

  it('applies part transforms and keeps mirrored parts right side out', () => {
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(sphereSoup(8), 3));
    g.setAttribute('normal', new Float32BufferAttribute(sphereSoup(8), 3));
    const part = new Mesh(g);
    part.position.set(10, 0, 0);
    part.scale.set(-1, 1, 1);
    const { corners, normals } = collectTriangles(new Group().add(part), true);
    expect(corners.length).toBe(sphereSoup(8).length);
    let volume = 0;
    for (let t = 0; t < corners.length; t += 9) {
      const [a, b, c] = [0, 3, 6].map((k) => sub(Array.from(corners.subarray(t + k, t + k + 3)), [10, 0, 0]));
      volume += dot(a, cross(b, c));
    }
    const plain = sphereSoup(8);
    let original = 0;
    for (let t = 0; t < plain.length; t += 9) {
      const [a, b, c] = [0, 3, 6].map((k) => Array.from(plain.subarray(t + k, t + k + 3)));
      original += dot(a, cross(b, c));
    }
    expect(volume).toBeCloseTo(original, 4);
    for (let i = 0; i < corners.length; i += 3) expect(normals![i]).toBeCloseTo(corners[i] - 10, 4);
  });
});

describe('mesh building', () => {
  it('round-trips packed normals', () => {
    for (const n of [[0, 1, 0], [0, 0, -1], [-0.6, 0, -0.8], [0.48, -0.6, 0.64]]) decodeNormal(encodeNormal(n[0], n[1], n[2])).forEach((v, i) => expect(v).toBeCloseTo(n[i], 2));
  });

  it('smooths curved surfaces, turns inside-out models around and detects holes', () => {
    const soup = sphereSoup(24);
    const inverted = new Float32Array(soup.length);
    for (let t = 0; t < soup.length; t += 9) [0, 6, 3].forEach((from, i) => inverted.set(soup.subarray(t + from, t + from + 3), t + i * 3));
    for (const s of [soup, inverted]) {
      const { mesh } = buildMesh(s, null);
      expect(mesh.closed).toBe(true);
      expect(mesh.normals.length).toBeLessThan(24 * 48 * 1.2); // smooth: about one vertex per position
      for (let i = 0; i < mesh.normals.length; i++) expect(dot(decodeNormal(mesh.normals[i]), Array.from(mesh.positions.subarray(i * 3, i * 3 + 3)))).toBeGreaterThan(0.98);
      const [a, b, c] = [0, 1, 2].map((k) => Array.from(mesh.positions.subarray(mesh.indices[k] * 3, mesh.indices[k] * 3 + 3)));
      expect(dot(cross(sub(b, a), sub(c, a)), a)).toBeGreaterThan(0);
    }
    const hole = soup.length / 2;
    expect(buildMesh(new Float32Array([...soup.subarray(0, hole), ...soup.subarray(hole + 9)]), null).mesh.closed).toBe(false);
  });

  it('drops broken triangles and copes with flat models', () => {
    const { mesh } = buildMesh(new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, NaN, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1]), null);
    expect(triangleCount(mesh)).toBe(1);
    expect(Math.abs(decodeNormal(mesh.normals[0])[1])).toBeCloseTo(1, 3);
    expect(mesh.positions.every(Number.isFinite)).toBe(true);
  });

  it('keeps the editor stand-in light', () => {
    const { mesh } = buildMesh(sphereSoup(100), null);
    expect(triangleCount(mesh)).toBeGreaterThan(PROXY_TRIANGLES * 4);
    expect(meshProxy(mesh).indices.length / 3).toBeLessThanOrEqual(PROXY_TRIANGLES);
    expect(meshWire(mesh).length).toBeGreaterThan(6000);
  });

  it('measures the real vertices when landing a model', () => {
    const { mesh } = buildMesh(sphereSoup(16), null);
    const o = createObject('mesh', { mesh, transform: { position: [0, 5, 0], rotation: [0, 0, 45], scale: [1, 1, 1] } });
    expect(worldBounds(o).min[1]).toBeCloseTo(4, 1);
  });
});

describe('BVH', () => {
  it('finds the same nearest hits as testing every triangle', () => {
    const { mesh } = buildMesh(sphereSoup(40), null);
    let seed = 1;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
    let hits = 0;
    let tests = 0;
    for (let r = 0; r < 200; r++) {
      const o = [rnd() * 3, rnd() * 3, rnd() * 3];
      const d = sub([rnd(), rnd(), rnd()], o);
      let brute = Infinity;
      for (let t = 0; t < mesh.indices.length; t += 3) {
        const [a, b, c] = [0, 1, 2].map((k) => Array.from(mesh.positions.subarray(mesh.indices[t + k] * 3, mesh.indices[t + k] * 3 + 3)));
        brute = Math.min(brute, hitTri(o, d, a, b, c));
      }
      const got = trace(mesh, o, d);
      tests += got.tests;
      if (brute < Infinity) hits++;
      if (brute === Infinity) expect(got.t).toBe(Infinity);
      else expect(got.t).toBeCloseTo(brute, 5);
    }
    expect(hits).toBeGreaterThan(50);
    expect(tests / 200).toBeLessThan(triangleCount(mesh) / 50);
  });

  it('stays within the traversal stack for badly distributed triangles', () => {
    const out: number[] = [];
    for (let i = 0; i < 4000; i++) {
      const x = 0.985 ** i;
      out.push(x, 0, 0, x, x, 0, x, 0, x);
    }
    const { mesh } = buildMesh(new Float32Array(out), null);
    expect(trace(mesh, [2, -0.9999, -0.9999], [-1, 1e-5, 1e-5]).stack).toBeLessThanOrEqual(MESH_STACK);
  });

  it('handles a single triangle', () => {
    const { mesh } = buildMesh(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), null);
    expect(trace(mesh, [-0.5, -0.5, 2], [1e-9, 1e-9, -1]).t).toBeCloseTo(2, 5);
  });
});

describe('models in scenes', () => {
  const box = async () => (await readModel('box.obj', bytes(BOX_OBJ))).mesh;

  it('packs models, sharing geometry; open ones and volume materials render as surfaces', async () => {
    const mesh = await box();
    const scene = modelScene(mesh);
    scene.objects[2] = { ...scene.objects[2], mesh: { ...mesh, closed: false }, material: { ...scene.objects[2].material, mode: 'volume' } };
    const packed = packScene(scene, () => null, { resolveMesh: () => ({ nodes: 2048, triangles: 2060, surface: -1 }) });
    const at = (row: number, texel: number) => Array.from(packed.objects.subarray((row * OBJ_TEXELS + texel) * 4, (row * OBJ_TEXELS + texel) * 4 + 4));
    expect(packed.objectCount).toBe(3);
    expect(at(0, OBJ.HEADER)[0]).toBe(TYPE_ID.mesh);
    expect(at(0, OBJ.P0).slice(0, 2)).toEqual([2048, 2060]);
    expect(at(0, OBJ.HEADER)[2]).toBe(0);
    expect(at(2, OBJ.HEADER)[2]).toBe(OBJ_FLAG.FLAT);
    expect(packed.hasVolumes).toBe(false);
    expect(packScene(scene, () => null).objectCount).toBe(1);
  });

  it('saves each model once and reopens copies sharing it', async () => {
    const mesh = await box();
    const text = serializeScene(modelScene(mesh));
    const doc = JSON.parse(text);
    expect(doc.fileVersion).toBe(3);
    expect(doc.models).toHaveLength(1);
    const back = deserializeScene(text);
    expect(back.objects.map((o) => o.type)).toEqual(['mesh', 'sphere', 'mesh']);
    expect(back.objects[0].mesh).toEqual(mesh);
    expect(back.objects[2].mesh).toBe(back.objects[0].mesh);
    expect(JSON.parse(serializeScene({ ...emptyScene(), objects: [createObject('cube')] })).fileVersion).toBe(2);
  });

  it('leaves damaged models out with a warning', async () => {
    const mesh = await box();
    expect(normalizeMesh({ ...mesh, indices: new Uint32Array([0, 1, 99]) })).toBeNull();
    expect(normalizeMesh({ ...mesh, positions: mesh.positions.map(() => NaN) })).toBeNull();
    const doc = JSON.parse(serializeScene(modelScene(mesh)));
    doc.models[0].indices = { u32: '!!' };
    const { scene, warnings } = deserializeSceneReport(JSON.stringify(doc));
    expect(scene.objects.map((o) => o.type)).toEqual(['sphere']);
    expect(warnings[0]).toContain('3D model');
  });

  it('share links carry the scene without its models', async () => {
    const r = decodeSharePayload(encodeSharePayload(modelScene(await box())));
    expect('scene' in r && r.scene.objects.map((o) => o.type)).toEqual(['sphere']);
  });

  it('autosaves only the name of a model and restores it from the model store', async () => {
    const mesh = await box();
    expect(writeAutosave(modelScene(mesh))).toBe(true);
    expect(autosaveModelKeys()).toEqual([modelKey(mesh)]);
    expect(loadAutosave(new Map([[modelKey(mesh), mesh]]))?.objects[0].mesh?.indices).toBe(mesh.indices);
    expect(loadAutosave(new Map())?.objects.map((o) => o.type)).toEqual(['sphere']);
  });
});

/** Two materials with texture coordinates: a quad each. */
const QUADS_OBJ = `mtllib quads.mtl
v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0
vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 5.25 -2
usemtl skin\nf 1/1 2/2 3/3 4/4\nusemtl eyes\nf 2/1 5/2 6/3 3/5\n`;
const QUADS_MTL = 'newmtl skin\nKd 0.5 0.5 0.5\nmap_Kd C:\\art\\Skin.png\nnewmtl eyes\nKd 1 0 0\n';
const PNG = (n: number) => new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, n]);

/** A textured triangle as .glb, using the retired specular-glossiness materials. */
function triangleGlb(): ArrayBuffer {
  const bin = new Uint8Array(80);
  new Float32Array(bin.buffer).set([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0.25]);
  bin.set(PNG(7), 60);
  const json = JSON.stringify({
    asset: { version: '2.0' },
    extensionsUsed: ['KHR_materials_pbrSpecularGlossiness'],
    extensionsRequired: ['KHR_materials_pbrSpecularGlossiness'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
    materials: [{ name: 'hide', extensions: { KHR_materials_pbrSpecularGlossiness: { diffuseFactor: [1, 0, 0, 1], diffuseTexture: { index: 0 } } } }],
    textures: [{ source: 0 }],
    images: [{ name: 'hide.png', mimeType: 'image/png', bufferView: 2 }],
    buffers: [{ byteLength: 80 }],
    bufferViews: [{ buffer: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 24 }, { buffer: 0, byteOffset: 60, byteLength: 9 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
    ],
  });
  const text = strToU8(json.padEnd(Math.ceil(json.length / 4) * 4));
  const out = new Uint8Array(28 + text.length + bin.length);
  const view = new DataView(out.buffer);
  [0x46546c67, 2, out.length, text.length, 0x4e4f534a].forEach((v, i) => view.setUint32(i * 4, v, true));
  out.set(text, 20);
  view.setUint32(20 + text.length, bin.length, true);
  view.setUint32(24 + text.length, 0x004e4942, true);
  out.set(bin, 28 + text.length);
  return out.buffer;
}

describe('textures', () => {
  const files = (list: Record<string, Uint8Array | string>) => Object.entries(list).map(([path, c]) => ({ path, bytes: typeof c === 'string' ? strToU8(c) : c }));

  it('unpacks zips within zips, picks the model and its nearest pictures', async () => {
    const inner = zipSync({ 'hero.fbx': strToU8('x'), 'hero.png': PNG(1), 'readme.txt': strToU8('no') });
    const all = await unzip('hero.zip', zipSync({ 'source/hero.zip': inner, 'textures/hero.png': PNG(2), '__MACOSX/hero.fbx': strToU8('x'), 'other.obj': strToU8('longer text') }));
    expect(all.map((f) => f.path).sort()).toEqual(['hero.zip/other.obj', 'hero.zip/source/hero.zip/hero.fbx', 'hero.zip/source/hero.zip/hero.png', 'hero.zip/textures/hero.png']);
    const { model, others } = mainModel(all)!;
    expect(model.path).toContain('hero.fbx');
    expect(others).toBe(1);
    const around = new Companions(all, model.path);
    expect(around.findImage('C:\\work\\HERO.psd')?.bytes[8]).toBe(1);
    expect(around.images()).toHaveLength(1);
  });

  it('pairs materials with pictures by name', () => {
    expect(matchImages(['body', 'limbs', 'eyes'], ['methuselah_diffuse.png', 'methuselah_eyes_diffuse.png', 'methuselah_limbs_diffuse.png'])).toEqual([0, 2, 1]);
    expect(matchImages(['a', 'b'], ['only.png'])).toEqual([0, 0]);
    expect(matchImages(['stone'], ['wood.png', 'grass.png'])).toEqual([-1]);
    expect(['Otachi_Normal.png', 'hero_norm.png', 'NormalGL_7e.png', 'x_roughness.jpg', 'Otachi_Emission.png'].every(isOtherMap)).toBe(true);
    expect(['Otachi_Diffuse.png', 'hero.png', 'Mask_BaseColor.png'].some(isOtherMap)).toBe(false);
    expect(imageType(PNG(0))).toBe('image/png');
    expect(imageType(strToU8('<svg onload="x">'))).toBeNull();
  });

  it('reads the materials of an .obj with its .mtl and pictures', async () => {
    const { mesh, skin } = await readModel('quads.obj', bytes(QUADS_OBJ), files({ 'quads.mtl': QUADS_MTL, 'skin.PNG': PNG(1), 'extra.png': PNG(2) }));
    expect(mesh.parts).toEqual([{ name: 'skin', start: 0, count: 2 }, { name: 'eyes', start: 2, count: 2 }]);
    expect(skin!.parts.map((p) => p.image?.name)).toEqual(['skin.PNG', undefined]);
    expect(skin!.parts[0].color).toEqual([1, 1, 1]);
    skin!.parts[1].color.forEach((v, i) => expect(v).toBeCloseTo([1, 0, 0][i], 3));
    expect(skin!.images).toHaveLength(1);
    // The corner at the origin has uv 0,0 (bottom left): v = 1 counted from the top.
    const corner = Array.from({ length: mesh.normals.length }, (_, i) => i).find((i) => mesh.positions[i * 3] === -1 && mesh.positions[i * 3 + 1] === -1)!;
    expect(Array.from(mesh.uvs!.subarray(corner * 2, corner * 2 + 2))).toEqual([0, 1]);
    // Whole repeats are dropped, their span is kept.
    expect(Math.max(...mesh.uvs!)).toBeLessThanOrEqual(5.25);
    expect(Math.min(...mesh.uvs!)).toBe(0);
  });

  it('matches pictures the file does not mention, and reports missing ones', async () => {
    const matched = await readModel('quads.obj', bytes(QUADS_OBJ.replace(/^mtllib.*$/m, '')), files({ 'q_eyes.png': PNG(1), 'q.png': PNG(2), 'q_normal.png': PNG(3) }));
    expect(matched.skin!.parts.map((p) => p.image?.name)).toEqual(['q.png', 'q_eyes.png']);
    const missing = await readModel('quads.obj', bytes(QUADS_OBJ), files({ 'quads.mtl': QUADS_MTL }));
    expect(missing.notes.join()).toContain('not found');
    expect((await readModel('box.obj', bytes(BOX_OBJ))).skin).toBeUndefined();
  });

  it('reads .glb with embedded pictures and old specular-glossiness materials', async () => {
    const { mesh, skin } = await readModel('tri.glb', triangleGlb());
    expect(triangleCount(mesh)).toBe(1);
    expect(skin!.parts[0].image).toMatchObject({ name: 'hide.png', type: 'image/png', bytes: PNG(7) });
    expect(skin!.parts[0].color).toEqual([1, 0, 0]);
    expect(Math.max(...mesh.uvs!)).toBe(1); // glTF images start at the top: not flipped
    expect(mesh.uvs).toContain(0.25);
  });

  it('keeps colors painted on vertices, through saving and packing', async () => {
    const painted = 'v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nv 1 1 0 1 1 1\nf 1 2 3\nf 2 4 3\n';
    const { mesh, skin } = await readModel('paint.obj', bytes(painted));
    expect(skin?.enabled).toBe(true);
    expect([...new Set(mesh.colors)].sort((a, b) => a - b)).toEqual([0x0000ff, 0x00ff00, 0xff0000, 0xffffff]);
    const at = (x: number, y: number) => mesh.colors![Array.from(mesh.normals.keys()).find((i) => mesh.positions[i * 3] === x && mesh.positions[i * 3 + 1] === y)!];
    expect([at(-1, -1), at(1, -1), at(-1, 1)]).toEqual([0xff0000, 0x00ff00, 0x0000ff]);
    const { data, surfaceOffset } = prepareMesh(mesh);
    expect(data[(surfaceOffset + 1) * 4 + 3]).toBe(2);
    expect(Array.from(data.subarray((surfaceOffset + 4) * 4, (surfaceOffset + 6) * 4))).toContain(0xff0000);
    const scene = modelScene(mesh);
    expect(deserializeScene(serializeScene(scene)).objects[0].mesh).toEqual(mesh);
    expect(normalizeMesh({ ...mesh, colors: new Uint32Array(2) })?.colors).toBeUndefined();
    // Without paint, or with nothing but black, nothing is stored.
    expect((await readModel('black.obj', bytes('v 0 0 0 0 0 0\nv 1 0 0 0 0 0\nv 0 1 0 0 0 0\nf 1 2 3\n'))).mesh.colors).toBeUndefined();
  });

  it('packs parts and surface records for the shader', async () => {
    const { mesh, skin } = await readModel('quads.obj', bytes(QUADS_OBJ), files({ 'quads.mtl': QUADS_MTL, 'skin.png': PNG(1) }));
    const { data, triangleOffset, surfaceOffset } = prepareMesh(mesh);
    expect(surfaceOffset).toBe(triangleOffset + 12);
    // Leaf order may differ from file order: x > 0 is the second quad.
    for (let t = 0; t < 4; t++) {
      const xs = [0, 1, 2].map((c) => data[(triangleOffset + t * 3 + c) * 4]);
      expect(data[(surfaceOffset + t * 2 + 1) * 4 + 2]).toBe(Math.max(...xs) > 0 ? 1 : 0);
    }
    const scene = modelScene(mesh);
    scene.objects = scene.objects.map((o) => (o.mesh ? { ...o, skin } : o));
    scene.objects[2] = { ...scene.objects[2], skin: { ...skin!, enabled: false } };
    const packed = packScene(scene, () => null, { resolveMesh: () => ({ nodes: 0, triangles: 8, surface: 20 }), resolveImage: () => 3 });
    const p0 = (row: number) => Array.from(packed.objects.subarray((row * OBJ_TEXELS + OBJ.P0) * 4, (row * OBJ_TEXELS + OBJ.P0) * 4 + 4));
    expect(p0(0)).toEqual([0, 8, 20, 0]);
    expect(p0(2)).toEqual([0, 8, -1, 0]);
    expect(packed.partCount).toBe(2);
    expect([packed.parts[3], packed.parts[7]]).toEqual([3, -1]);
  });

  it('lets a new material show instead of the textures, in one undo step', async () => {
    const { mesh, skin } = await readModel('quads.obj', bytes(QUADS_OBJ), files({ 'quads.mtl': QUADS_MTL, 'skin.png': PNG(1) }));
    const scene = modelScene(mesh);
    scene.objects = scene.objects.map((o) => (o.mesh ? { ...o, skin } : o));
    useStore.getState().loadScene(scene);
    const before = useStore.getState().scene.objects[0];
    const now = () => useStore.getState().scene.objects[0];
    const black = { ...defaultMaterial(), name: 'Black', diffuseColor: [0, 0, 0] as Vec3 };
    useStore.getState().setMaterial([before.id], black);
    expect(now().material.name).toBe('Black');
    expect(now().skin).toEqual({ ...skin, enabled: false });
    expect(useStore.getState().scene.objects[2].skin?.enabled).toBe(true);
    useStore.getState().undo();
    expect(now()).toEqual(before);
    useStore.getState().setMaterial([before.id], { ...before.material, reflection: 1 }, { keepSkin: true });
    expect(now().skin?.enabled).toBe(true);
    expect(sameDiffuse(before.material, now().material)).toBe(true);
    expect(sameDiffuse(before.material, black)).toBe(false);
  });

  it('saves and autosaves each picture once', async () => {
    const { mesh, skin } = await readModel('quads.obj', bytes(QUADS_OBJ), files({ 'quads.mtl': QUADS_MTL, 'skin.png': PNG(1) }));
    const scene = modelScene(mesh);
    scene.objects = scene.objects.map((o) => (o.mesh ? { ...o, skin } : o));
    const text = serializeScene(scene);
    expect(JSON.parse(text).images).toHaveLength(1);
    const back = deserializeScene(text);
    expect(back.objects[0].mesh).toEqual(mesh);
    expect(back.objects[0].skin).toEqual(skin);
    expect(back.objects[2].skin!.images[0]).toBe(back.objects[0].skin!.images[0]);
    expect(writeAutosave(scene)).toBe(true);
    const image = skin!.images[0];
    expect(autosaveModelKeys()).toEqual([modelKey(mesh), modelKey(image)]);
    const stored = new Map<string, MeshData | MeshImage>([[modelKey(mesh), mesh], [modelKey(image), image]]);
    expect(loadAutosave(stored)?.objects[0].skin?.parts[0].image).toEqual(image);
    // A picture that is gone or is not a picture leaves the plain color.
    const doc = JSON.parse(text);
    doc.images[0].type = 'image/svg+xml';
    const { scene: repaired, warnings } = deserializeSceneReport(JSON.stringify(doc));
    expect(repaired.objects[0].skin!.parts[0].image).toBeUndefined();
    expect(warnings[0]).toContain('texture');
  });
});
