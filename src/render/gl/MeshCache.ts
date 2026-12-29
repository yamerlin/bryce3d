/**
 * Imported models on the GPU: one RGBA32F texture shared by the main render and the previews,
 * each distinct model once (copies of an object share it). Models that are neither in use nor
 * pinned by the running render are dropped when room is needed.
 */
import { MESH_TEX_WIDTH, prepareMesh, type PreparedMesh } from '../meshBvh';
import type { MeshSlot } from '../pack';
import type { MeshData } from '@/core/types';

/** 8192 rows x 2048 RGBA32F texels = 256 MB, about 2.5 million triangles. */
const MAX_ROWS = 8192;

interface Entry {
  prepared: PreparedMesh;
  row: number;
  lastUse: number;
}

export class MeshCache {
  private tex: WebGLTexture | null = null;
  private capacity = 0;
  private next = 0;
  private clock = 0;
  private entries = new Map<MeshData, Entry>();
  private pinned = new Set<MeshData>();
  private readonly maxRows: number;
  /** Bumps when slots or their availability change, invalidating resident scene packing. */
  version = 0;

  constructor(private gl: WebGL2RenderingContext) {
    this.maxRows = Math.min(MAX_ROWS, gl.getParameter(gl.MAX_TEXTURE_SIZE) as number);
    this.allocate(1);
  }

  get texture(): WebGLTexture | null {
    return this.tex;
  }

  /** Start a packing pass: models used from now on are protected from eviction. */
  beginPack(): void {
    this.clock++;
  }

  /** Keep these models resident (the running main render's models). */
  pin(meshes: MeshData[]): void {
    const next = new Set(meshes);
    if (next.size === this.pinned.size && [...next].every((m) => this.pinned.has(m))) return;
    this.pinned = next;
    this.version++;
  }

  resolve = (mesh: MeshData): MeshSlot | null => {
    let e = this.entries.get(mesh);
    if (!e) {
      const prepared = prepareMesh(mesh);
      if (this.next + prepared.rows > this.capacity && !this.makeRoom(prepared.rows)) return null;
      e = { prepared, row: this.next, lastUse: this.clock };
      this.next += prepared.rows;
      this.entries.set(mesh, e);
      this.upload(e);
    }
    e.lastUse = this.clock;
    const base = e.row * MESH_TEX_WIDTH;
    const { triangleOffset, surfaceOffset } = e.prepared;
    return { nodes: base, triangles: base + triangleOffset, surface: surfaceOffset < 0 ? -1 : base + surfaceOffset };
  };

  private makeRoom(rows: number): boolean {
    let live = 0;
    for (const [mesh, e] of this.entries) {
      if (e.lastUse === this.clock || this.pinned.has(mesh)) live += e.prepared.rows;
      else this.entries.delete(mesh);
    }
    const fits = live + rows <= this.maxRows;
    this.allocate(Math.min(this.maxRows, Math.max(this.capacity, 2 ** Math.ceil(Math.log2(live + (fits ? rows : 0) || 1)))));
    return fits;
  }

  /** New texture with the remaining models packed from the top. */
  private allocate(rows: number): void {
    const gl = this.gl;
    if (this.tex) gl.deleteTexture(this.tex);
    this.tex = gl.createTexture();
    this.capacity = rows;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, MESH_TEX_WIDTH, rows);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.next = 0;
    for (const e of this.entries.values()) {
      e.row = this.next;
      this.next += e.prepared.rows;
      this.upload(e);
    }
    this.version++;
  }

  private upload(e: Entry): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, e.row, MESH_TEX_WIDTH, e.prepared.rows, gl.RGBA, gl.FLOAT, e.prepared.data);
  }

  dispose(): void {
    if (this.tex) this.gl.deleteTexture(this.tex);
    this.tex = null;
    this.entries.clear();
  }
}
