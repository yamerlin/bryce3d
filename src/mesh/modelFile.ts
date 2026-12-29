/**
 * Read .obj / .fbx / .glb / .gltf files into one MeshData and its colors. Every mesh of the
 * file is merged into a single Bryce object. Of the file's materials the color, the color
 * texture and the colors painted on vertices are kept; other maps, animation, lines and points are ignored; rigged models are
 * taken in the pose the file opens in. Loaders are fetched on first use.
 */
import { type BufferGeometry, Color, type Loader, LoadingManager, type Material, type Matrix3, type Mesh, type Object3D, SRGBColorSpace, type SkinnedMesh, Texture, Vector2, Vector3 } from 'three';
import type { MeshImage, MeshSkin, RGB } from '@/core/types';
import { MAX_MODEL_TRIANGLES, MAX_PARTS, buildMesh, type BuiltMesh, type SurfaceData } from './build';
import { createImage } from './images';
import { Companions, isOtherMap, matchImages, type PackedFile } from './package';

const MAX_BYTES = 300 * 1024 * 1024;
const EMPTY_URL = 'data:application/octet-stream;base64,';
/** Shapes game exporters add for physics, not meant to be seen. */
const COLLIDER = /mmd_tools_rigid|rigid_?body|collider|collision|^(UCX|UBX|USP|UCP)_/i;

export interface ModelRead extends BuiltMesh {
  skin?: MeshSkin;
  /** Things worth telling the user. */
  notes: string[];
}

/** A material as the loaders give it; `userData.image` of a texture is an index into the pictures read. */
type FileMaterial = Material & { color?: Color; map?: Texture | null };

interface Collected {
  corners: Float32Array;
  normals: Float32Array | null;
  surface?: SurfaceData;
  materials: FileMaterial[];
  colliders: number;
}

interface Segment {
  mesh: Mesh;
  geometry: BufferGeometry;
  start: number;
  count: number;
  part: number;
}

/** Merge the triangles of every mesh under `root`, in root space, grouped by material. */
export function collectTriangles(root: Object3D, useNormals: boolean): Collected {
  root.updateMatrixWorld(true);
  const all: Mesh[] = [];
  root.traverse((o) => {
    const mesh = o as Mesh;
    if (mesh.isMesh && mesh.geometry?.attributes.position) all.push(mesh);
  });
  const isCollider = (m: Mesh) => !m.visible || COLLIDER.test(m.name) || [m.material].flat().every((x) => COLLIDER.test(x?.name ?? ''));
  const seen = all.filter((m) => !isCollider(m));
  const meshes = seen.length ? seen : all;

  const materials: FileMaterial[] = [];
  const partOf = new Map<string, number>();
  const partFor = (m: FileMaterial | undefined): number => {
    const map = m?.map;
    const key = m ? [m.name, m.color?.getHexString(), map?.userData.image, map?.channel, map?.offset.toArray(), map?.repeat.toArray(), map?.rotation].join('|') : '';
    let part = partOf.get(key);
    if (part === undefined) {
      part = Math.min(materials.length, MAX_PARTS - 1);
      if (part === materials.length) materials.push(m ?? ({ name: '' } as FileMaterial));
      partOf.set(key, part);
    }
    return part;
  };
  const segments: Segment[] = [];
  let skinned = false;
  let total = 0;
  for (const mesh of meshes) {
    const geometry = mesh.geometry;
    const count = Math.floor((geometry.index ?? geometry.attributes.position).count / 3) * 3;
    if ((mesh as SkinnedMesh).isSkinnedMesh) {
      skinned = true;
      (mesh as SkinnedMesh).skeleton.update();
    }
    const list = [mesh.material].flat() as FileMaterial[];
    const groups = Array.isArray(mesh.material) && geometry.groups.length ? geometry.groups : [{ start: 0, count, materialIndex: 0 }];
    for (const g of groups) {
      const n = Math.floor(Math.max(0, Math.min(g.count, count - g.start)) / 3) * 3;
      if (n) segments.push({ mesh, geometry, start: g.start, count: n, part: partFor(list[g.materialIndex ?? 0]) });
      total += n;
    }
  }
  const colliders = all.length - meshes.length;
  if (total / 3 > MAX_MODEL_TRIANGLES) return { corners: new Float32Array(total * 3), normals: null, materials, colliders }; // buildMesh reports the limit
  segments.sort((a, b) => a.part - b.part);

  const corners = new Float32Array(total * 3);
  // Skinning moves the vertices away from the file's normals: they are rebuilt instead.
  const normals = useNormals && !skinned && segments.every((p) => p.geometry.attributes.normal) ? new Float32Array(total * 3) : null;
  const uvs = segments.some((p) => p.geometry.attributes.uv) ? new Float32Array(total * 2) : null;
  const colors = segments.some((p) => p.geometry.attributes.color) ? new Uint32Array(total).fill(0xffffff) : null;
  const parts = new Uint16Array(total / 3);
  const v = new Vector3();
  const t = new Vector2();
  const paint = new Color();
  let w = 0;
  for (const { mesh, geometry, start, count, part } of segments) {
    const mirrored = mesh.matrixWorld.determinant() < 0;
    if (normals) mesh.normalMatrix.getNormalMatrix(mesh.matrixWorld);
    const map = materials[part].map;
    const uv = geometry.attributes[map?.channel ? `uv${map.channel}` : 'uv'] ?? geometry.attributes.uv;
    let uvMatrix: Matrix3 | null = null;
    if (map) {
      map.updateMatrix();
      uvMatrix = map.matrix;
    }
    parts.fill(part, w / 3, (w + count) / 3);
    for (let i = 0; i < count; i++) {
      // A mirrored part would come out inside out: swap two corners of each triangle.
      const c = start + (mirrored && i % 3 ? i + (i % 3 === 1 ? 1 : -1) : i);
      const src = geometry.index ? geometry.index.getX(c) : c;
      mesh.getVertexPosition(src, v).applyMatrix4(mesh.matrixWorld);
      v.toArray(corners, w * 3);
      if (normals) v.fromBufferAttribute(geometry.attributes.normal, src).applyNormalMatrix(mesh.normalMatrix).toArray(normals, w * 3);
      if (uvs && uv) {
        t.set(uv.getX(src), uv.getY(src));
        if (uvMatrix) t.applyMatrix3(uvMatrix);
        t.toArray(uvs, w * 2);
      }
      if (colors && geometry.attributes.color?.getX(src) >= 0) colors[w] = paint.fromBufferAttribute(geometry.attributes.color, src).getHex();
      w++;
    }
  }
  return { corners, normals, surface: { uvs, colors, partOf: parts, names: materials.map((m) => m.name ?? '') }, materials, colliders };
}

/** Collects the pictures a file asks for, instead of letting three.js load them. */
class PictureDesk {
  readonly requests: { key: string; name: string; read: () => Promise<Uint8Array | null> }[] = [];
  readonly manager = new LoadingManager();
  private urls: string[] = [];

  constructor(private around: Companions) {
    // Never let a file make the page request the addresses it names: only its companions are read.
    this.manager.setURLModifier((url) => {
      if (/^(data|blob):/.test(url)) return url;
      const file = around.find(url);
      if (!file) return EMPTY_URL;
      const local = URL.createObjectURL(new Blob([file.bytes as BlobPart]));
      this.urls.push(local);
      return local;
    });
    // FBX and MTL textures: hand out an empty texture that remembers what it stands for.
    const stub = { path: '', setPath: () => stub, setCrossOrigin: () => stub, load: (url: string) => this.texture(url) };
    this.manager.addHandler(/./, stub as unknown as Loader);
  }

  texture(url: string): Texture {
    if (url.startsWith('blob:')) this.urls.push(url);
    if (/^(data|blob):/.test(url)) return this.add(url, '', async () => new Uint8Array(await (await fetch(url)).arrayBuffer()));
    const file = this.around.findImage(url);
    return this.add(file?.path ?? url, file?.path ?? url, () => Promise.resolve(file?.bytes ?? null));
  }

  /** One request per distinct key: materials sharing a picture keep sharing it. */
  add(key: string, name: string, read: () => Promise<Uint8Array | null>): Texture {
    const texture = new Texture();
    const known = this.requests.findIndex((r) => r.key === key);
    texture.userData.image = known >= 0 ? known : this.requests.push({ key, name, read }) - 1;
    return texture;
  }

  dispose(): void {
    this.urls.forEach((u) => URL.revokeObjectURL(u));
  }
}

async function parseObj(text: string, around: Companions, desk: PictureDesk): Promise<Object3D> {
  const { OBJLoader } = await import('three/examples/jsm/loaders/OBJLoader.js');
  const loader = new OBJLoader();
  const named = [...text.matchAll(/^\s*mtllib\s+(.+?)\s*$/gm)].map((m) => around.find(m[1])).filter((f) => f !== null);
  const only = around.only('mtl');
  const libraries = named.length ? named : only ? [only] : [];
  if (libraries.length) {
    const { MTLLoader } = await import('three/examples/jsm/loaders/MTLLoader.js');
    const creator = new MTLLoader(desk.manager).parse(libraries.map((f) => new TextDecoder().decode(f.bytes)).join('\n'), '');
    creator.preload();
    loader.setMaterials(creator);
  }
  return loader.parse(text);
}

interface GltfJson {
  extensionsRequired?: string[];
  images?: { name?: string; uri?: string; bufferView?: number; mimeType?: string }[];
  textures?: { source?: number; extensions?: Record<string, { source?: number }> }[];
  materials?: { extensions?: Record<string, { diffuseFactor?: number[]; diffuseTexture?: object }>; pbrMetallicRoughness?: object }[];
}

/** Rewrite what the loader no longer or not always understands into plain glTF. */
function simplifyGltf(json: GltfJson): void {
  for (const t of json.textures ?? []) {
    for (const key of ['EXT_texture_webp', 'EXT_texture_avif']) t.source ??= t.extensions?.[key]?.source;
    delete t.extensions;
  }
  const old = 'KHR_materials_pbrSpecularGlossiness';
  for (const m of json.materials ?? []) {
    const e = m.extensions?.[old];
    if (e) m.pbrMetallicRoughness = { baseColorFactor: e.diffuseFactor, baseColorTexture: e.diffuseTexture };
  }
  json.extensionsRequired = json.extensionsRequired?.filter((e) => e !== old);
}

async function parseGltf(data: ArrayBuffer, desk: PictureDesk): Promise<Object3D> {
  const [{ GLTFLoader }, { MeshoptDecoder }] = await Promise.all([import('three/examples/jsm/loaders/GLTFLoader.js'), import('three/examples/jsm/libs/meshopt_decoder.module.js')]);
  const loader = new GLTFLoader(desk.manager);
  loader.setMeshoptDecoder(MeshoptDecoder);
  loader.register((parser) => {
    const json = parser.json as GltfJson;
    simplifyGltf(json);
    return {
      name: 'bryce3d-pictures',
      loadTexture: async (index: number) => {
        const image = json.images?.[json.textures?.[index].source ?? -1];
        let texture = new Texture();
        if (image?.uri) texture = desk.texture(image.uri);
        else if (image?.bufferView !== undefined) {
          const view = image.bufferView;
          texture = desk.add(`#${view}`, image.name ?? '', async () => new Uint8Array((await parser.getDependency('bufferView', view)) as ArrayBuffer));
        }
        texture.flipY = false;
        return texture;
      },
    };
  });
  try {
    return (await loader.parseAsync(data, '')).scene;
  } catch (e) {
    if (e instanceof Error && /DRACO/i.test(e.message)) throw new Error('it uses Draco compression, which is not supported. Export it again without compression.', { cause: e });
    throw e;
  }
}

/**
 * glTF colors painted on vertices always tint the texture. In .fbx and .obj files they are often
 * leftovers or masks: they only count where there is no texture, and when not all black.
 */
function dropStrayColors({ colors, partOf }: SurfaceData, skin: MeshSkin): void {
  if (!colors) return;
  const painted = skin.parts.map(() => false);
  for (let i = 0; i < colors.length; i++) if (colors[i]) painted[partOf[Math.floor(i / 3)]] = true;
  for (let i = 0; i < colors.length; i++) {
    const part = partOf[Math.floor(i / 3)];
    if (skin.parts[part].image || !painted[part]) colors[i] = 0xffffff;
  }
}

/** Colors of the file's materials, or undefined when it has nothing but a plain grey. */
async function makeSkin(materials: FileMaterial[], { names, uvs, colors: painted }: SurfaceData, around: Companions, desk: PictureDesk, multiply: boolean, notes: string[]): Promise<MeshSkin | undefined> {
  const made = new Map<number, MeshImage | null>();
  const wanted = [...new Set(materials.map((m) => m.map?.userData.image as number | undefined).filter((i) => i !== undefined))];
  await Promise.all(
    wanted.map(async (i) => {
      const { name, read } = desk.requests[i];
      const user = materials.find((m) => m.map?.userData.image === i);
      const label = name || user?.map?.name || user?.name || 'texture';
      const bytes = await read().catch(() => null);
      made.set(i, bytes?.length ? await createImage(label, bytes) : null);
    }),
  );
  const linked = materials.map((m) => made.get(m.map?.userData.image as number) ?? undefined);
  const images = [...new Set(linked.filter((i) => i !== undefined))];

  // No working link: match the color pictures that came with the model by name.
  if (uvs && !images.length) {
    for (const f of around.images()) {
      const name = f.path.slice(f.path.lastIndexOf('/') + 1);
      if (isOtherMap(name)) continue;
      const image = await createImage(name, f.bytes);
      if (image) images.push(image);
    }
  }
  if (!linked.some(Boolean) && images.length) {
    matchImages(names, images.map((i) => i.name)).forEach((k, i) => (linked[i] = k < 0 ? undefined : images[k]));
    if (linked.some(Boolean)) notes.push('textures matched by name');
    if (!linked.every(Boolean)) notes.push('some parts found no texture: see the Model tab of its attributes');
  } else if (!images.length && wanted.length) notes.push('its textures were not found: import them together with the model');

  const parts = materials.map((m, i): MeshSkin['parts'][number] => {
    // FBX and OBJ files often keep a leftover color under a texture that replaces it.
    const c = m.color && !(linked[i] && !multiply) ? m.color.getRGB({ r: 1, g: 1, b: 1 }, SRGBColorSpace) : { r: 1, g: 1, b: 1 };
    const color = [c.r, c.g, c.b].map((x) => Math.round(Math.min(1, Math.max(0, x)) * 1e4) / 1e4) as RGB;
    return linked[i] ? { color, image: linked[i] } : { color };
  });
  const colors = parts.map((p) => p.color);
  const plain = colors.every((c) => c.every((x, k) => x > 0.7 && Math.abs(x - c[0]) < 0.02 && Math.abs(x - colors[0][k]) < 0.02));
  return images.length || painted?.some((c) => c !== 0xffffff) || !plain ? { enabled: true, parts, images } : undefined;
}

/** Read one model. `files` are the files that came with it. */
export async function readModel(name: string, data: ArrayBuffer, files: PackedFile[] = [], path = name): Promise<ModelRead> {
  if (data.byteLength > MAX_BYTES) throw new Error('the file is larger than 300 MB.');
  const around = new Companions(files, path);
  const desk = new PictureDesk(around);
  const notes: string[] = [];
  try {
    const gltf = /\.(glb|gltf)$/i.test(name);
    let root: Object3D;
    let useNormals = true;
    if (/\.obj$/i.test(name)) {
      const text = new TextDecoder().decode(data);
      useNormals = /^\s*vn\s/m.test(text);
      root = await parseObj(text, around, desk);
    } else if (gltf) root = await parseGltf(data, desk);
    else {
      const { FBXLoader } = await import('three/examples/jsm/loaders/FBXLoader.js');
      root = new FBXLoader(desk.manager).parse(data, '');
    }
    const { corners, normals, surface, materials, colliders } = collectTriangles(root, useNormals);
    if (!gltf && surface?.uvs) for (let i = 1; i < surface.uvs.length; i += 2) surface.uvs[i] = 1 - surface.uvs[i]; // their images start at the bottom
    const skin = surface && (await makeSkin(materials, surface, around, desk, gltf, notes));
    if (skin && !gltf) dropStrayColors(surface, skin);
    const built = buildMesh(corners, normals, name, surface);
    if (colliders) notes.push(`${colliders} hidden or collision shape${colliders > 1 ? 's' : ''} left out`);
    return skin ? { ...built, skin, notes } : { ...built, notes };
  } finally {
    desk.dispose();
  }
}
