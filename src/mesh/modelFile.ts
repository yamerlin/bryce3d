/**
 * Read .obj / .fbx files into one MeshData. Every mesh of the file is merged into a single
 * Bryce object with one material. Materials, textures, animation, lines and points are ignored;
 * rigged FBX models are taken in the pose the file opens in. Loaders are fetched on first use.
 */
import { type BufferGeometry, LoadingManager, type Mesh, type Object3D, type SkinnedMesh, Vector3 } from 'three';
import { MAX_MODEL_TRIANGLES, buildMesh, type BuiltMesh } from './build';

export const isModelFile = (name: string) => /\.(obj|fbx)$/i.test(name);
const MAX_BYTES = 300 * 1024 * 1024;
const EMPTY_IMAGE = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';

/** Merge the triangles of every mesh under `root`, in root space. */
export function collectTriangles(root: Object3D, useNormals: boolean): { corners: Float32Array; normals: Float32Array | null } {
  root.updateMatrixWorld(true);
  const parts: { mesh: Mesh; geometry: BufferGeometry; count: number }[] = [];
  let skinned = false;
  let total = 0;
  root.traverse((o) => {
    const mesh = o as Mesh;
    const geometry = mesh.geometry as BufferGeometry | undefined;
    if (!mesh.isMesh || !geometry?.attributes.position) return;
    const count = Math.floor((geometry.index ?? geometry.attributes.position).count / 3) * 3;
    if ((mesh as SkinnedMesh).isSkinnedMesh) {
      skinned = true;
      (mesh as SkinnedMesh).skeleton.update();
    }
    parts.push({ mesh, geometry, count });
    total += count;
  });
  if (total / 3 > MAX_MODEL_TRIANGLES) return { corners: new Float32Array(total * 3), normals: null }; // buildMesh reports the limit
  const corners = new Float32Array(total * 3);
  // Skinning moves the vertices away from the file's normals: they are rebuilt instead.
  const normals = useNormals && !skinned && parts.every((p) => p.geometry.attributes.normal) ? new Float32Array(total * 3) : null;
  const v = new Vector3();
  let w = 0;
  for (const { mesh, geometry, count } of parts) {
    const mirrored = mesh.matrixWorld.determinant() < 0;
    for (let i = 0; i < count; i++) {
      // A mirrored part would come out inside out: swap two corners of each triangle.
      const c = mirrored && i % 3 ? i + (i % 3 === 1 ? 1 : -1) : i;
      const src = geometry.index ? geometry.index.getX(c) : c;
      mesh.getVertexPosition(src, v).applyMatrix4(mesh.matrixWorld);
      v.toArray(corners, w);
      if (normals) {
        v.fromBufferAttribute(geometry.attributes.normal, src);
        // Inverse-transpose without building a normal matrix per vertex.
        v.applyNormalMatrix(mesh.normalMatrix.getNormalMatrix(mesh.matrixWorld)).toArray(normals, w);
      }
      w += 3;
    }
  }
  return { corners, normals };
}

export async function readModel(name: string, data: ArrayBuffer): Promise<BuiltMesh> {
  if (data.byteLength > MAX_BYTES) throw new Error('the file is larger than 300 MB.');
  if (/\.obj$/i.test(name)) {
    const { OBJLoader } = await import('three/examples/jsm/loaders/OBJLoader.js');
    const text = new TextDecoder().decode(data);
    const { corners, normals } = collectTriangles(new OBJLoader().parse(text), /^\s*vn\s/m.test(text));
    return buildMesh(corners, normals, name);
  }
  const { FBXLoader } = await import('three/examples/jsm/loaders/FBXLoader.js');
  // Textures are not used: never let a file make the page request the images it names.
  const manager = new LoadingManager();
  manager.setURLModifier(() => EMPTY_IMAGE);
  const { corners, normals } = collectTriangles(new FBXLoader(manager).parse(data, ''), true);
  return buildMesh(corners, normals, name);
}
