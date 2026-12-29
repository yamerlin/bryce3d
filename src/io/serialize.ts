/**
 * Scene <-> JSON text (.bryce.json files and autosave). The file is the Scene itself plus a
 * format marker; terrain heights are base64 (Float32, or Uint16 when large).
 * Imported models are listed once under "models" and their textures under "images"; objects refer to them by number. Loading always
 * goes through normalizeScene, so old, partial or hand-edited files still open.
 */
import type { MeshData, MeshImage, Scene, TerrainData } from '@/core/types';
import { base64ToBytes, base64ToF32, base64ToU32, bytesToBase64, f32ToBase64, heightsToU16Base64, u16Base64ToHeights, u32ToBase64 } from './heights';
import { NOT_A_SCENE, isObj, normalizeSceneReport, type NormalizeReport } from './normalize';

export { normalizeScene, normalizeSceneReport, type NormalizeReport } from './normalize';

export const FILE_FORMAT = 'bryce3d-web-scene';
/** 1 = the foundation format (no marker), 2 = scenes without models, 3 = with "models". */
export const FILE_VERSION = 2;
export const FILE_VERSION_MODELS = 3;

export interface SerializeOptions {
  /**
   * How terrain heights are written:
   * auto   = Float32 up to 256 x 256, Uint16 above (default);
   * f32 / u16 = always that encoding;
   * recipe = omit heights of terrains that have a recipe (rebuilt on load), Uint16 for the rest.
   */
  heights?: 'auto' | 'f32' | 'u16' | 'recipe';
  /** Write this key instead of a model's geometry or a texture's bytes (kept elsewhere, see modelStore.ts). */
  modelKey?: (data: MeshData | MeshImage) => string;
  /** JSON indentation (default none). */
  space?: number;
}

/** JSON text for a .bryce.json file. */
export function serializeScene(scene: Scene, options: SerializeOptions = {}): string {
  const mode = options.heights ?? 'auto';
  const models: MeshData[] = [];
  const images: MeshImage[] = [];
  const ref = <T>(list: T[], item: T) => {
    if (!list.includes(item)) list.push(item);
    return { ref: list.indexOf(item) };
  };
  const objects = scene.objects.map((o) => {
    if (!o.mesh) return o;
    const skin = o.skin && { ...o.skin, parts: o.skin.parts.map((p) => (p.image ? { ...p, image: ref(images, p.image) } : p)), images: o.skin.images.map((i) => ref(images, i)) };
    return { ...o, mesh: ref(models, o.mesh), ...(skin ? { skin } : {}) };
  });
  const stored = <T extends MeshData | MeshImage>(list: T[]) => list.map((m) => (options.modelKey ? { key: options.modelKey(m) } : m));
  const doc = {
    format: FILE_FORMAT,
    fileVersion: models.length ? FILE_VERSION_MODELS : FILE_VERSION,
    ...scene,
    objects,
    ...(models.length ? { models: stored(models) } : {}),
    ...(images.length ? { images: stored(images) } : {}),
  };
  return JSON.stringify(
    doc,
    function (this: unknown, key: string, value: unknown) {
      if (value instanceof Uint32Array) return { u32: u32ToBase64(value) };
      if (value instanceof Uint8Array) return { u8: bytesToBase64(value) };
      if ((key === 'positions' || key === 'uvs') && value instanceof Float32Array) return { f32: f32ToBase64(value) };
      if (key !== 'heights' || !(value instanceof Float32Array)) return value;
      const owner = this as Partial<TerrainData>;
      if (mode === 'recipe' && owner.recipe) return undefined;
      const big = value.length > 256 * 256;
      if (mode === 'f32' || (mode === 'auto' && !big)) return { f32: f32ToBase64(value) };
      return { u16: heightsToU16Base64(value) };
    },
    options.space,
  );
}

const BINARY_KEYS = ['heights', 'positions', 'normals', 'indices', 'uvs', 'colors', 'bytes'];

function reviveBinary(key: string, value: unknown): unknown {
  if (!BINARY_KEYS.includes(key) || !isObj(value)) return value;
  try {
    if (typeof value.f32 === 'string') return base64ToF32(value.f32);
    if (typeof value.u8 === 'string') return base64ToBytes(value.u8);
    if (typeof value.u32 === 'string') return base64ToU32(value.u32);
    if (typeof value.u16 === 'string') return u16Base64ToHeights(value.u16);
  } catch {
    return null; // damaged data: normalizeScene repairs or skips the object and reports it
  }
  return value;
}

/** Parse scene text, collecting repair warnings. Throws a readable Error when it is not a scene. */
export function deserializeSceneReport(text: string, stored?: Map<string, MeshData | MeshImage>): NormalizeReport {
  let raw: unknown;
  try {
    raw = JSON.parse(text, reviveBinary);
  } catch {
    throw new Error(`${NOT_A_SCENE.slice(0, -1)} (it is not valid JSON).`);
  }
  if (stored && isObj(raw)) {
    for (const list of ['models', 'images'] as const) {
      const items: unknown = raw[list];
      if (Array.isArray(items)) raw[list] = items.map((m: unknown) => (isObj(m) && typeof m.key === 'string' ? stored.get(m.key) : m));
    }
  }
  return normalizeSceneReport(raw);
}

/** Parse a .bryce.json file. Throws a readable Error when the text is not a scene. */
export function deserializeScene(text: string): Scene {
  return deserializeSceneReport(text).scene;
}
