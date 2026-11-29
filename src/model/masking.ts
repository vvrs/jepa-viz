/**
 * Multi-block masking: four target blocks, and a context block with every target patch removed.
 * Same rule as `training/masks.py`, which records how it differs from the official sampler.
 */
import type { Masks } from "./jepa";

export const NUM_TARGETS = 4;
const TARGET_SCALE: [number, number] = [0.15, 0.2];
const TARGET_ASPECT: [number, number] = [0.75, 1.5];
const CONTEXT_SCALE: [number, number] = [0.85, 1.0];
const MIN_CONTEXT = 10;

/** mulberry32: small, seedable, good enough to place rectangles. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function blockSize(rand: () => number, grid: number, scale: [number, number], aspect: [number, number]): [number, number] {
  const r = rand();
  const area = Math.floor(grid * grid * (scale[0] + r * (scale[1] - scale[0])));
  const ar = aspect[0] + r * (aspect[1] - aspect[0]);
  const clamp = (v: number) => Math.min(grid, Math.max(1, Math.round(v)));
  return [clamp(Math.sqrt(area * ar)), clamp(Math.sqrt(area / ar))];
}

function place(rand: () => number, grid: number, h: number, w: number): Set<number> {
  const top = Math.floor(rand() * (grid - h + 1));
  const left = Math.floor(rand() * (grid - w + 1));
  const cells = new Set<number>();
  for (let y = top; y < top + h; y++) for (let x = left; x < left + w; x++) cells.add(y * grid + x);
  return cells;
}

const sorted = (s: Iterable<number>) => [...s].sort((a, b) => a - b);

export function sampleMasks(seed: number, grid: number): Masks {
  const rand = rng(seed);
  const tSize = blockSize(rand, grid, TARGET_SCALE, TARGET_ASPECT);
  const cSize = blockSize(rand, grid, CONTEXT_SCALE, [1, 1]);
  for (;;) {
    const targets = Array.from({ length: NUM_TARGETS }, () => place(rand, grid, ...tSize));
    const context = place(rand, grid, ...cSize);
    for (const t of targets) for (const p of t) context.delete(p);
    if (context.size >= MIN_CONTEXT) return { context: sorted(context), targets: targets.map(sorted) };
  }
}

/** Patches no network is asked about: outside the context and outside every target block. */
export function unusedPatches(masks: Masks, numPatches: number): number[] {
  const used = new Set([...masks.context, ...masks.targets.flat()]);
  return Array.from({ length: numPatches }, (_, i) => i).filter((p) => !used.has(p));
}
