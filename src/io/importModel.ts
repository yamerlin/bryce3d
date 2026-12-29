/** File > Import 3D Model: put .obj / .fbx files into the scene as Bryce objects. */
import { getActiveCamera } from '@/core/cameraOps';
import { useStore } from '@/core/store';
import type { MeshData, SceneObject, Vec3 } from '@/core/types';
import { MAX_SCENE_TRIANGLES, triangleCount } from '@/mesh/build';
import { readModel } from '@/mesh/modelFile';
import { creationTransform } from '@/ui/edit/placement';

/** Largest half-extent of a freshly imported model, in world units (a default cube is 2). */
const IMPORT_SIZE = 4;

/** Triangles of the distinct models in a scene (copies share theirs). */
export function sceneModelTriangles(objects: SceneObject[]): number {
  const meshes = new Set<MeshData>();
  for (const o of objects) if (o.mesh) meshes.add(o.mesh);
  return [...meshes].reduce((sum, m) => sum + triangleCount(m), 0);
}

export async function importModel(file: File): Promise<boolean> {
  const status = (text: string) => useStore.getState().showStatus(text);
  status(`Importing ${file.name}…`);
  try {
    // Let the status line paint: parsing a large file blocks the page for a moment.
    await new Promise((resolve) => setTimeout(resolve, 30));
    const { mesh, halfExtents } = await readModel(file.name, await file.arrayBuffer());
    const s = useStore.getState();
    const objects = s.scene.objects;
    if (sceneModelTriangles(objects) + triangleCount(mesh) > MAX_SCENE_TRIANGLES) {
      throw new Error(`the scene's models would exceed ${MAX_SCENE_TRIANGLES.toLocaleString('en-US')} triangles.`);
    }
    const k = IMPORT_SIZE / Math.max(...halfExtents);
    const scale = halfExtents.map((h) => h * k) as Vec3;
    const name = file.name.replace(/\.[^.]+$/, '').trim().slice(0, 80) || 'Model';
    s.createObject('mesh', { name, mesh, transform: creationTransform('mesh', getActiveCamera() ?? s.scene.camera, objects, scale) });
    status(`Imported ${name} (${triangleCount(mesh).toLocaleString('en-US')} triangles)`);
    return true;
  } catch (e) {
    status(`Could not import ${file.name}: ${e instanceof Error ? e.message : 'the file could not be read.'}`);
    return false;
  }
}

/** Ask for model files and import them. */
export function pickModels(): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = '.obj,.fbx';
  input.multiple = true;
  input.onchange = async () => {
    for (const file of Array.from(input.files ?? [])) await importModel(file);
  };
  input.click();
}
