/**
 * The files of one import: picked or dropped together, or packed in a .zip (possibly zips
 * within zips). Finds the model among them, and the pictures a model refers to.
 */

export interface PackedFile {
  /** Slash-separated; a zip counts as a folder. */
  path: string;
  bytes: Uint8Array;
}

/** Most to least complete, when the same model comes in several formats. */
const MODEL_TYPES = ['glb', 'gltf', 'fbx', 'obj'];
const IMAGE = /\.(png|jpe?g|webp|gif|bmp|avif|tga)$/i;
const MAX_UNPACKED = 1024 * 1024 * 1024;
const MAX_DEPTH = 4;

const base = (path: string) => path.slice(path.lastIndexOf('/') + 1);
const stem = (path: string) => base(path).replace(/\.[^.]*$/, '').toLowerCase();
const extension = (path: string) => /\.([^./]+)$/.exec(path)?.[1].toLowerCase() ?? '';

export const isModelFile = (name: string) => MODEL_TYPES.includes(extension(name));
export const isImageFile = (name: string) => IMAGE.test(name);
export const isImportFile = (name: string) => isModelFile(name) || extension(name) === 'zip';

/** Unpack a zip and every zip inside it. */
export async function unzip(name: string, bytes: Uint8Array): Promise<PackedFile[]> {
  const { unzipSync } = await import('three/examples/jsm/libs/fflate.module.js');
  const out: PackedFile[] = [];
  let total = 0;
  const open = (folder: string, data: Uint8Array, depth: number) => {
    const entries = unzipSync(data, {
      filter: (f) => {
        const wanted = !/(^|\/)(__MACOSX\/|\.)/.test(f.name) && (isImportFile(f.name) || isImageFile(f.name) || /\.(mtl|bin)$/i.test(f.name));
        if (wanted) total += f.originalSize;
        if (total > MAX_UNPACKED) throw new Error('the archive is larger than 1 GB once unpacked.');
        return wanted;
      },
    });
    for (const [entry, content] of Object.entries(entries)) {
      const path = `${folder}/${entry.replace(/\\/g, '/')}`;
      if (extension(path) !== 'zip') out.push({ path, bytes: content });
      else if (depth < MAX_DEPTH) open(path, content, depth + 1);
    }
  };
  open(name, bytes, 1);
  return out;
}

/** The model to import from an archive: the most complete format, then the largest file. */
export function mainModel(files: PackedFile[]): { model: PackedFile; others: number } | null {
  const rank = (f: PackedFile) => MODEL_TYPES.indexOf(extension(f.path));
  const models = files.filter((f) => isModelFile(f.path)).sort((a, b) => rank(a) - rank(b) || b.bytes.length - a.bytes.length);
  if (!models.length) return null;
  return { model: models[0], others: new Set(models.map((m) => stem(m.path))).size - 1 };
}

/** The files around a model, nearest folder first. */
export class Companions {
  private files: PackedFile[];

  constructor(files: PackedFile[], model: string) {
    const shared = (path: string) => {
      const [a, b] = [path.split('/'), model.split('/')];
      let n = 0;
      while (n < a.length - 1 && a[n] === b[n]) n++;
      return n * 100 - a.length;
    };
    this.files = files.filter((f) => f.path !== model).sort((a, b) => shared(b.path) - shared(a.path));
  }

  /** A file by the path or URL a model gives for it: only the file name counts. */
  find(reference: string): PackedFile | null {
    let name = reference;
    try {
      name = decodeURIComponent(reference);
    } catch {
      // not an encoded URL
    }
    const wanted = base(name.replace(/\\/g, '/')).trim().toLowerCase();
    return this.files.find((f) => base(f.path).toLowerCase() === wanted) ?? null;
  }

  /** A picture by reference; one saved in another format (model.psd -> model.png) will do. */
  findImage(reference: string): PackedFile | null {
    const exact = this.find(reference);
    if (exact && isImageFile(exact.path)) return exact;
    const wanted = stem(reference.replace(/\\/g, '/'));
    return this.images().find((f) => stem(f.path) === wanted) ?? null;
  }

  /** The pictures, without second copies of the same file name. */
  images(): PackedFile[] {
    const seen = new Set<string>();
    return this.files.filter((f) => isImageFile(f.path) && !seen.has(stem(f.path)) && seen.add(stem(f.path)));
  }

  only(type: string): PackedFile | null {
    const found = this.files.filter((f) => extension(f.path) === type);
    return found.length === 1 ? found[0] : null;
  }
}

/** Words of a name: "Body_Color2" -> body, color, 2. */
function words(name: string): string[] {
  return name.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase().match(/\p{L}+|\d+/gu) ?? [];
}

const COLOR_WORDS = ['diffuse', 'diff', 'color', 'colour', 'albedo', 'basecolor', 'base', 'col', 'texture', 'tex', 'map', 'd'];
const OTHER_WORDS = [
  'normal', 'normals', 'norm', 'nrm', 'nor', 'n', 'gl', 'bump', 'height', 'disp', 'displacement', 'rough', 'roughness', 'metal', 'metallic', 'metalness', 'metallicroughness', 'orm', 'arm', 'rma',
  'ao', 'occlusion', 'spec', 'specular', 'gloss', 'glossiness', 'opacity', 'alpha', 'mask', 'emission', 'emissive', 'emit', 'cavity', 'curvature', 'thickness', 'preview', 'thumbnail', 'render', 'screenshot',
];

/** True for normal maps, roughness maps, previews...: pictures that are not surface colors. */
export function isOtherMap(name: string): boolean {
  const w = words(name.replace(/\.[^.]*$/, '').replace(/NormalGL|NormalDX/, 'Normal'));
  return !w.some((x) => COLOR_WORDS.slice(0, 7).includes(x)) && w.some((x) => OTHER_WORDS.includes(x));
}

/**
 * Pair materials with pictures by name, for files that do not say which picture goes where:
 * "limbs" gets "hero_limbs_diffuse.png", and the one left over ("hero_diffuse.png") goes to
 * the materials nothing else matches. Returns a picture index (or -1) per material.
 */
export function matchImages(materials: string[], images: string[]): number[] {
  if (images.length <= 1) return materials.map(() => images.length - 1);
  const lists = images.map((n) => words(n.replace(/\.[^.]*$/, '')).filter((w) => !COLOR_WORDS.includes(w)));
  const own = lists.map((l) => l.filter((w) => !lists.every((o) => o.includes(w))));
  const result = materials.map((name) => {
    const w = words(name);
    const joined = w.join('');
    const score = (l: string[]) => l.reduce((sum, x) => sum + (w.includes(x) ? 2 * x.length : x.length > 2 && joined.includes(x) ? x.length : 0), 0);
    const scores = own.map(score);
    const best = Math.max(...scores);
    return best > 0 ? scores.indexOf(best) : -1;
  });
  const left = images.map((_, i) => i).filter((i) => !result.includes(i));
  const plain = left.filter((i) => !own[i].length);
  const spare = plain.length === 1 ? plain[0] : left.length === 1 ? left[0] : -1;
  return result.map((r) => (r < 0 ? spare : r));
}
