/**
 * Model textures on the GPU: one array texture shared by the main render and the previews,
 * every picture scaled to the same square layer (texture coordinates do not care). The layer
 * size follows the largest picture in use and shrinks when many must fit.
 */
import type { MeshImage } from '@/core/types';
import { MAX_IMAGE_SIZE, decodedImage } from '@/mesh/images';

const MAX_BYTES = 384 * 1024 * 1024;
const MAX_LAYERS = 256;

const levels = (size: number) => Math.floor(Math.log2(size)) + 1;

/** Side of the square layers for `count` pictures whose largest side is `largest`. */
export function layerSize(largest: number, count: number, limit = MAX_IMAGE_SIZE): number {
  let size = Math.min(limit, 2 ** Math.ceil(Math.log2(Math.max(1, largest))));
  while (size > 64 && ((size * size * 4 * 4) / 3) * count > MAX_BYTES) size /= 2;
  return size;
}

export class TextureCache {
  private tex: WebGLTexture | null = null;
  private layers = new Map<MeshImage, number>();
  private pinned = new Set<MeshImage>();
  /** Bumps when layers move, invalidating resident scene packing. */
  version = 0;

  constructor(private gl: WebGL2RenderingContext) {
    this.build([]);
  }

  get texture(): WebGLTexture | null {
    return this.tex;
  }

  /** Keep these pictures resident (the running main render's). */
  pin(images: MeshImage[]): void {
    this.pinned = new Set(images);
  }

  /** Layer of a picture, or -1 when it is not available. */
  resolve = (image: MeshImage): number => this.layers.get(image) ?? -1;

  /** Make the pictures of a scene resident, all at once. */
  ensure(images: MeshImage[]): void {
    const wanted = images.filter(decodedImage);
    if (wanted.every((i) => this.layers.has(i))) return;
    this.build([...new Set([...wanted, ...this.pinned])].filter(decodedImage).slice(0, MAX_LAYERS));
  }

  private build(images: MeshImage[]): void {
    const gl = this.gl;
    if (this.tex) gl.deleteTexture(this.tex);
    this.layers = new Map(images.map((image, i) => [image, i]));
    this.version++;
    this.tex = gl.createTexture();
    const bitmaps = images.map((i) => decodedImage(i)!);
    const limit = Math.min(MAX_IMAGE_SIZE, gl.getParameter(gl.MAX_TEXTURE_SIZE) as number);
    const size = layerSize(Math.max(1, ...bitmaps.map((b) => Math.max(b.width, b.height))), images.length, limit);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, levels(size), gl.SRGB8_ALPHA8, size, size, Math.max(1, images.length));
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);
    if (!images.length) return;
    // Scale on the GPU: each picture with its own mipmaps, copied from the level nearest in size.
    const [read, draw] = [gl.createFramebuffer(), gl.createFramebuffer()];
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, read);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, draw);
    gl.disable(gl.SCISSOR_TEST);
    bitmaps.forEach((bitmap, layer) => {
      const { width: w, height: h } = bitmap;
      const source = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, source);
      gl.texStorage2D(gl.TEXTURE_2D, levels(Math.max(w, h)), gl.SRGB8_ALPHA8, w, h);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
      gl.generateMipmap(gl.TEXTURE_2D);
      let level = 0;
      while (Math.min(w, h) >> (level + 1) >= size) level++;
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, source, level);
      gl.framebufferTextureLayer(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.tex, 0, layer);
      gl.blitFramebuffer(0, 0, Math.max(1, w >> level), Math.max(1, h >> level), 0, 0, size, size, gl.COLOR_BUFFER_BIT, gl.LINEAR);
      gl.deleteTexture(source);
    });
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.deleteFramebuffer(read);
    gl.deleteFramebuffer(draw);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tex);
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  }

  dispose(): void {
    if (this.tex) this.gl.deleteTexture(this.tex);
    this.tex = null;
    this.layers.clear();
  }
}
