/** The Model tab's colors and textures: one row per material of the imported file. */
import { useStore } from '@/core/store';
import type { MeshImage, MeshSkin, RGB, SceneObject } from '@/core/types';
import { createImage, decodeImage } from '@/mesh/images';
import { ColorSwatch, Select, Toggle } from '@/ui/kit';

const LOAD = 'load';
const NONE = 'none';

/** Ask for a picture file. */
function pickImage(done: (image: MeshImage) => void): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/*,.tga';
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    const image = await createImage(file.name, new Uint8Array(await file.arrayBuffer()));
    if (image && (await decodeImage(image))) done(image);
    else useStore.getState().showStatus(`${file.name} could not be read as a picture.`);
  };
  input.click();
}

export function ModelSkin({ o, update }: { o: SceneObject; update: (p: Partial<SceneObject>) => void }) {
  const parts = o.mesh?.parts;
  if (!parts) return null;
  const skin: MeshSkin = o.skin ?? { enabled: false, parts: parts.map(() => ({ color: [1, 1, 1] as RGB })), images: [] };
  const setPart = (i: number, part: MeshSkin['parts'][number], images = skin.images) => update({ skin: { ...skin, images, parts: skin.parts.map((p, k) => (k === i ? part : p)) } });
  const options = [{ value: NONE, label: 'No texture' }, ...skin.images.map((image, i) => ({ value: String(i), label: image.name || `Texture ${i + 1}` })), { value: LOAD, label: 'Load a picture…' }];
  return (
    <>
      <Toggle
        label="Use the model's own colors and textures"
        value={skin.enabled}
        onChange={(enabled) => update({ skin: { ...skin, enabled } })}
        hint="They replace the diffuse color of the Bryce material. Turn off to use the Bryce material alone. Applying another material turns them off"
      />
      {skin.enabled && (
        <div className="model-parts">
          {parts.map((part, i) => {
            const current = skin.parts[i];
            return (
              <div key={i} className="model-parts__row">
                <span className="model-parts__name" title={part.name}>
                  {part.name || `Part ${i + 1}`}
                </span>
                <ColorSwatch label="Color" hint="Color of this part. A texture is multiplied by it" value={current.color} onChange={(color) => setPart(i, { ...current, color })} />
                {o.mesh?.uvs && (
                  <Select
                    hint="Texture of this part"
                    width={210}
                    value={current.image ? String(skin.images.indexOf(current.image)) : NONE}
                    options={options}
                    onChange={(v) => {
                      if (v === LOAD) pickImage((image) => setPart(i, { color: [1, 1, 1], image }, [...skin.images, image]));
                      else if (v === NONE) setPart(i, { color: current.color });
                      else setPart(i, { color: current.color, image: skin.images[Number(v)] });
                    }}
                  />
                )}
              </div>
            );
          })}
          {o.mesh?.colors && <p className="dlg-note">Colors painted on the model itself multiply the ones above.</p>}
        </div>
      )}
    </>
  );
}
