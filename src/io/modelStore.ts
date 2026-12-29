/**
 * Imported models and their textures for the autosave, in IndexedDB: they are far too big for localStorage and
 * never change once imported, so each is written once and the autosaved scene just names it.
 */
import type { MeshData, MeshImage } from '@/core/types';
import { normalizeMesh } from '@/mesh/build';
import { normalizeImage } from '@/mesh/images';

export type Stored = MeshData | MeshImage;

const DB = 'bryce3d-web';
const STORE = 'models';
/** Unused models are kept this long: another tab or its undo history may still need them. */
const KEEP_MS = 14 * 24 * 3600 * 1000;

const keys = new WeakMap<Stored, string>();
const written = new WeakSet<Stored>();

export function modelKey(mesh: Stored): string {
  let key = keys.get(mesh);
  if (!key) keys.set(mesh, (key = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`));
  return key;
}

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error('blocked'));
  });
}

async function withStore<T>(mode: IDBTransactionMode, run: (s: IDBObjectStore) => IDBRequest<T>[]): Promise<T[]> {
  const db = await open();
  try {
    return await new Promise<T[]>((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const reqs = run(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(reqs.map((r) => r.result));
      tx.onerror = tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

/** Write the models that are not stored yet. Resolves false when the browser refuses. */
export async function storeModels(meshes: Iterable<Stored>): Promise<boolean> {
  const fresh = [...new Set(meshes)].filter((m) => !written.has(m));
  if (!fresh.length) return true;
  fresh.forEach((m) => written.add(m));
  try {
    await withStore('readwrite', (s) => fresh.map((mesh) => s.put({ mesh, at: Date.now() }, modelKey(mesh))));
    return true;
  } catch {
    fresh.forEach((m) => written.delete(m));
    return false;
  }
}

/** Load models by key (missing or damaged ones are left out) and forget long-unused others. */
export async function loadModels(wanted: string[]): Promise<Map<string, Stored>> {
  const out = new Map<string, Stored>();
  try {
    const found = await withStore('readonly', (s) => wanted.map((k) => s.get(k) as IDBRequest<{ mesh: unknown } | undefined>));
    found.forEach((rec, i) => {
      const mesh = normalizeMesh(rec?.mesh) ?? normalizeImage(rec?.mesh);
      if (!mesh) return;
      keys.set(mesh, wanted[i]);
      written.add(mesh);
      out.set(wanted[i], mesh);
    });
  } catch {
    // storage unavailable: the scene opens without its models and says so
  }
  return out;
}

export async function pruneModels(used: string[]): Promise<void> {
  try {
    const stored = (await withStore('readonly', (s) => [s.getAllKeys()]))[0].map(String).filter((k) => !used.includes(k));
    // Keys start with their creation time: no need to read the geometry back.
    const old = stored.filter((k) => !(Date.now() - parseInt(k.split('-')[0], 36) < KEEP_MS));
    if (old.length) await withStore('readwrite', (s) => old.map((k) => s.delete(k)));
  } catch {
    // storage unavailable
  }
}
