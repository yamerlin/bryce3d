/**
 * The loading screen. Its markup and style live in index.html, so it shows before any script
 * has loaded; this component moves its bar along and fades it out once the editor is complete
 * (see startup.ts). On the first visit of a session it stays at least long enough to be read.
 * Skipped for automation (headless screenshots) unless ?splash=1.
 */
import { useEffect, useRef } from 'react';
import { startupProgress } from './startup';

const KEY = 'bryce3d-web:splash-seen';
const POLL_MS = 100;
const FADE_MS = 480;
/** Shortest showing on the first visit, from the opening of the page. */
const FIRST_MS = 1600;
/**
 * With a cold driver cache the ray tracer can compile for half a minute, while the rest of the
 * editor already works: once the tools are ready, it is only waited for this long.
 */
const TRACER_MS = 8000;
/** The editor opens anyway after this long. */
const LIMIT_MS = 25_000;

let first: boolean | null = null;

/** First visit of this browser session, decided once per page load (StrictMode runs effects twice). */
function isFirstVisit(): boolean {
  if (first !== null) return first;
  first = true;
  try {
    if (sessionStorage.getItem(KEY)) first = false;
    else sessionStorage.setItem(KEY, '1');
  } catch {
    // storage unavailable: every visit is a first one
  }
  return first;
}

function isSkipped(): boolean {
  const q = new URLSearchParams(location.search).get('splash');
  return q === null ? navigator.webdriver : q === '0';
}

/** onDone(first) runs when the screen is gone (first = first visit, false when it was skipped). */
export function Splash({ onDone }: { onDone?: (first: boolean) => void }) {
  const doneRef = useRef(onDone);
  useEffect(() => {
    doneRef.current = onDone;
  });

  useEffect(() => {
    const screen = document.getElementById('splash');
    if (!screen || isSkipped()) {
      screen?.remove();
      doneRef.current?.(false);
      return;
    }
    const greet = isFirstVisit();
    const bar = screen.querySelector<HTMLElement>('.splash__fill');
    const label = screen.querySelector<HTMLElement>('.splash__label');
    const mounted = performance.now();
    let toolsAt = 0;
    let fade: ReturnType<typeof setTimeout> | undefined;
    const poll = () => {
      const p = startupProgress();
      if (bar) bar.style.transform = `scaleX(${p.fraction})`;
      if (label && label.textContent !== p.label) label.textContent = p.label;
      const now = performance.now();
      if (!p.toolsReady) toolsAt = 0;
      else if (!toolsAt) toolsAt = now;
      const complete = p.done && (!greet || now >= FIRST_MS);
      if (!complete && !(toolsAt && now - toolsAt > TRACER_MS) && now - mounted < LIMIT_MS) return;
      clearInterval(timer);
      screen.classList.add('is-leaving');
      fade = setTimeout(() => {
        screen.remove();
        doneRef.current?.(greet);
      }, FADE_MS);
    };
    const timer = setInterval(poll, POLL_MS);
    return () => {
      clearInterval(timer);
      clearTimeout(fade);
    };
  }, []);

  return null;
}
