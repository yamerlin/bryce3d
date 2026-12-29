/**
 * Pictures used as model textures. A scene keeps the encoded file (small, saved as is); the
 * decoded pixels live in a side cache, filled before the picture enters the scene so that
 * rendering never has to wait for them.
 */
import type { MeshImage, Scene } from '@/core/types';

/** Largest side kept in memory and on the GPU. */
export const MAX_IMAGE_SIZE = 4096;
const TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/gif', 'image/bmp', 'image/avif'];

const decoded = new WeakMap<MeshImage, ImageBitmap>();

export const decodedImage = (image: MeshImage): ImageBitmap | null => decoded.get(image) ?? null;

/** What a picture file really is, whatever its name says. */
export function imageType(b: Uint8Array): string | null {
  const ascii = (from: number, to: number) => String.fromCharCode(...b.subarray(from, to));
  if (b[0] === 0x89 && ascii(1, 4) === 'PNG') return 'image/png';
  if (b[0] === 0xff && b[1] === 0xd8) return 'image/jpeg';
  if (ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP') return 'image/webp';
  if (ascii(0, 4) === 'GIF8') return 'image/gif';
  if (ascii(4, 12) === 'ftypavif') return 'image/avif';
  if (ascii(0, 2) === 'BM') return 'image/bmp';
  return null;
}

/** Decode a picture for rendering. False when the browser cannot read it. */
export async function decodeImage(image: MeshImage): Promise<boolean> {
  if (decoded.has(image)) return true;
  try {
    const options: ImageBitmapOptions = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
    let bitmap = await createImageBitmap(new Blob([image.bytes as BlobPart], { type: image.type }), options);
    const k = MAX_IMAGE_SIZE / Math.max(bitmap.width, bitmap.height);
    if (k < 1) {
      const large = bitmap;
      bitmap = await createImageBitmap(large, { ...options, resizeWidth: Math.max(1, Math.round(large.width * k)), resizeHeight: Math.max(1, Math.round(large.height * k)), resizeQuality: 'high' });
      large.close();
    }
    decoded.set(image, bitmap);
    return true;
  } catch {
    return false;
  }
}

export const skinImages = (scene: Scene): MeshImage[] => [...new Set(scene.objects.flatMap((o) => o.skin?.images ?? []))];

/** Decode every texture of a scene: call it before the scene is opened. */
export async function decodeSceneImages(scene: Scene): Promise<Scene> {
  await Promise.all(skinImages(scene).map(decodeImage));
  return scene;
}

/** Targa is common in game models but unknown to browsers: store it as PNG. */
async function tgaToPng(bytes: Uint8Array): Promise<Uint8Array | null> {
  const { TGALoader } = await import('three/examples/jsm/loaders/TGALoader.js');
  const { data, width, height } = new TGALoader().parse(bytes.slice().buffer) as unknown as { data: Uint8Array; width: number; height: number };
  const pixels = new Uint8ClampedArray(data);
  // Transparency is not used; without this a canvas would lose the colors under it.
  for (let i = 3; i < pixels.length; i += 4) pixels[i] = 255;
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext('2d')!.putImageData(new ImageData(pixels, width, height), 0, 0);
  return new Uint8Array(await (await canvas.convertToBlob({ type: 'image/png' })).arrayBuffer());
}

/** Make a texture of a picture file, or null when it is not a picture. */
export async function createImage(name: string, bytes: Uint8Array): Promise<MeshImage | null> {
  let type = imageType(bytes);
  let content = bytes;
  if (!type && /\.tga$/i.test(name)) {
    const png = await tgaToPng(bytes).catch(() => null);
    if (!png) return null;
    content = png;
    type = 'image/png';
  }
  // Copy: the bytes may be a view into a whole unpacked archive.
  return type ? { name: name.slice(name.lastIndexOf('/') + 1).slice(0, 120), type, bytes: content.slice() } : null;
}

/** Validate a picture from a scene file. */
export function normalizeImage(raw: unknown): MeshImage | null {
  const r = raw as Partial<MeshImage> | null | undefined;
  if (!r || !(r.bytes instanceof Uint8Array) || !r.bytes.length || typeof r.type !== 'string' || !TYPES.includes(r.type)) return null;
  return { name: typeof r.name === 'string' ? r.name.slice(0, 120) : '', type: r.type, bytes: r.bytes };
}
