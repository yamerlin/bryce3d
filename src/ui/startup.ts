/**
 * What the loading screen waits for once the app is on the page: the tool icons and the
 * first Nano Preview, which also means the ray tracer's shaders are compiled.
 */
import { pendingIcons } from './icons/iconRenderer';

export interface StartupProgress {
  /** 0..1 */
  fraction: number;
  label: string;
  toolsReady: boolean;
  done: boolean;
}

let previewReady = false;
let mostIcons = 0;

/** The Nano Preview has drawn its first picture, or will not draw one by itself. */
export function markPreviewReady(): void {
  previewReady = true;
}

/** Overall progress: the page and its scripts are the first 30%, icons go to 70%, the preview ends it. */
export function progressOf(iconsLeft: number, iconsTotal: number, preview: boolean): StartupProgress {
  const icons = iconsTotal ? 1 - iconsLeft / iconsTotal : 1;
  const label = iconsLeft ? 'Preparing the tools…' : preview ? 'Ready' : 'Preparing the ray tracer…';
  return { fraction: 0.3 + 0.4 * icons + (preview ? 0.3 : 0), label, toolsReady: !iconsLeft, done: !iconsLeft && preview };
}

export function startupProgress(): StartupProgress {
  const left = pendingIcons();
  mostIcons = Math.max(mostIcons, left);
  return progressOf(left, mostIcons, previewReady);
}
