/** File > Import 3D Model: put model files (or zips of them) into the scene as Bryce objects. */
import { getActiveCamera } from '@/core/cameraOps';
import { useStore } from '@/core/store';
import type { MeshData, SceneObject, Vec3 } from '@/core/types';
import { MAX_SCENE_TRIANGLES, triangleCount } from '@/mesh/build';
import { decodeImage } from '@/mesh/images';
import { readModel } from '@/mesh/modelFile';
import { isImportFile, isModelFile, mainModel, unzip, type PackedFile } from '@/mesh/package';
import { creationTransform } from '@/ui/edit/placement';

/** Largest half-extent of a freshly imported model, in world units (a default cube is 2). */
const IMPORT_SIZE = 4;

/** Triangles of the distinct models in a scene (copies share theirs). */
export function sceneModelTriangles(objects: SceneObject[]): number {
  const meshes = new Set<MeshData>();
  for (const o of objects) if (o.mesh) meshes.add(o.mesh);
  return [...meshes].reduce((sum, m) => sum + triangleCount(m), 0);
}

interface ImportItem {
  /** Name of the file the user picked. */
  label: string;
  model: PackedFile;
  /** Everything that came with it. */
  files: PackedFile[];
  notes: string[];
}

const plural = (n: number, what: string) => `${n} ${what}${n > 1 ? 's' : ''}`;

async function importOne({ label, model, files, notes }: ImportItem): Promise<string> {
  const fileName = model.path.slice(model.path.lastIndexOf('/') + 1);
  const { bytes } = model;
  const whole = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength;
  const read = await readModel(fileName, (whole ? bytes.buffer : bytes.slice().buffer) as ArrayBuffer, files, model.path);
  const { mesh, halfExtents } = read;
  let { skin } = read;
  notes = [...notes, ...read.notes];
  if (skin) {
    const ok = await Promise.all(skin.images.map(decodeImage));
    const bad = new Set(skin.images.filter((_, i) => !ok[i]));
    if (bad.size) {
      notes.push(`${plural(bad.size, 'texture')} could not be read`);
      skin = { ...skin, images: skin.images.filter((i) => !bad.has(i)), parts: skin.parts.map((p) => (p.image && bad.has(p.image) ? { color: p.color } : p)) };
    }
  }
  const s = useStore.getState();
  const objects = s.scene.objects;
  if (sceneModelTriangles(objects) + triangleCount(mesh) > MAX_SCENE_TRIANGLES) {
    throw new Error(`the scene's models would exceed ${MAX_SCENE_TRIANGLES.toLocaleString('en-US')} triangles.`);
  }
  const k = IMPORT_SIZE / Math.max(...halfExtents);
  const scale = halfExtents.map((h) => h * k) as Vec3;
  // Archives usually carry the better name ("source/scene.gltf").
  const stem = (n: string) => n.replace(/\.[^.]+$/, '').trim();
  const name = (/^(scene|model|source|untitled)$/i.test(stem(fileName)) ? stem(label) : stem(fileName)).slice(0, 80) || 'Model';
  s.createObject('mesh', { name, mesh, ...(skin ? { skin } : {}), transform: creationTransform('mesh', getActiveCamera() ?? s.scene.camera, objects, scale) });
  const textures = new Set(skin?.parts.flatMap((p) => (p.image ? [p.image] : []))).size;
  const facts = [`${triangleCount(mesh).toLocaleString('en-US')} triangles`, ...(textures ? [plural(textures, 'texture')] : []), ...notes];
  return `Imported ${name} (${facts.join('; ')})`;
}

/**
 * Import the models among these files. Pictures and .mtl files picked with a model belong to
 * it; a zip is a package of its own, giving one model.
 */
export async function importModels(files: File[]): Promise<void> {
  const status = (text: string) => useStore.getState().showStatus(text);
  const loose: PackedFile[] = [];
  const failed = (name: string, e: unknown) => status(`Could not import ${name}: ${e instanceof Error ? e.message : 'the file could not be read.'}`);
  const run = async (name: string, work: () => Promise<string>) => {
    status(`Importing ${name}…`);
    // Let the status line paint: parsing a large file blocks the page for a moment.
    await new Promise((resolve) => setTimeout(resolve, 30));
    try {
      status(await work());
    } catch (e) {
      failed(name, e);
    }
  };
  for (const file of files) {
    const bytes = async () => new Uint8Array(await file.arrayBuffer());
    if (/\.zip$/i.test(file.name)) {
      await run(file.name, async () => {
        const content = await unzip(file.name, await bytes());
        const found = mainModel(content);
        if (!found) throw new Error('there is no .obj, .fbx, .glb or .gltf model in it.');
        return importOne({ label: file.name, model: found.model, files: content, notes: found.others ? [`${plural(found.others, 'other model')} in the archive left out`] : [] });
      });
    } else {
      try {
        loose.push({ path: file.name, bytes: await bytes() });
      } catch (e) {
        failed(file.name, e);
      }
    }
  }
  const models = loose.filter((f) => isModelFile(f.path));
  for (const model of models) await run(model.path, () => importOne({ label: model.path, model, files: loose, notes: [] }));
  if (!files.some((f) => isImportFile(f.name))) status('Pick a model (.obj, .fbx, .glb, .gltf or .zip) together with its textures.');
}

/** Ask for model files and import them. */
export function pickModels(): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = '.obj,.fbx,.glb,.gltf,.zip,.mtl,.bin,.tga,image/*';
  input.multiple = true;
  input.onchange = () => void importModels(Array.from(input.files ?? []));
  input.click();
}
