/** Palette and colour maps. Every tensor cell's colour is decided here, on the CPU, once per rebuild. */
import type { Mat } from "../model/mat";

export type RGB = readonly [number, number, number];

export function hex(h: string): RGB {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export const css = (c: RGB) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

/** Who a tensor belongs to. Colour follows the network, so a glance tells the three apart. */
/** "gradient" paints backward-pass quantities and weight changes; "output" paints the probe's scores. */
export type Role = "context" | "target" | "predictor" | "weight" | "image" | "loss" | "gradient" | "output";

export const BG = hex("#090c13");
export const ZERO = hex("#161d2b");
export const GHOST = hex("#111724");

export const ROLE: Record<Role, { pos: RGB; neg: RGB }> = {
  context: { pos: hex("#2ee6c8"), neg: hex("#2f7dff") },
  target: { pos: hex("#ffc53d"), neg: hex("#ff5a3c") },
  predictor: { pos: hex("#c98bff"), neg: hex("#ff5fae") },
  weight: { pos: hex("#a9bad9"), neg: hex("#3a5aa3") },
  image: { pos: hex("#ffffff"), neg: hex("#000000") },
  loss: { pos: hex("#ff6b57"), neg: hex("#ff6b57") },
  gradient: { pos: hex("#ff9a3d"), neg: hex("#45b4ff") },
  output: { pos: hex("#a6e85c"), neg: hex("#e8647c") },
};

/** Outline colour of each target block on the image, by block index. */
export const TARGET_TINTS: RGB[] = [hex("#ffc53d"), hex("#ff8f3d"), hex("#ffe27a"), hex("#ff6f61")];

export type Paint = (col: number, row: number) => RGB;

function mix(a: RGB, b: RGB, t: number): RGB {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** A magnitude that most cells sit under, so one outlier doesn't flatten the rest to black. */
export function robustScale(data: Float32Array): number {
  if (data.length === 0) return 1;
  const stride = Math.max(1, Math.floor(data.length / 4096));
  const sample: number[] = [];
  for (let i = 0; i < data.length; i += stride) sample.push(Math.abs(data[i]));
  sample.sort((a, b) => a - b);
  return sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.985))] || 1e-6;
}

/** Signed values: zero is the dark tile, positive glows in the role colour, negative in its partner. */
export function diverging(role: Role, scale: number): (v: number) => RGB {
  const { pos, neg } = ROLE[role];
  // weights are mostly mid-sized noise; a straighter curve keeps them from reading as a grey slab
  const gamma = role === "weight" ? 1.15 : 0.75;
  return (v) => {
    const t = Math.min(1, Math.abs(v) / scale);
    return mix(ZERO, v >= 0 ? pos : neg, Math.pow(t, gamma));
  };
}

/** Values in [0, 1], such as attention weights: dark, through the role colour, to white. */
export function sequential(role: Role, scale = 1): (v: number) => RGB {
  const { pos } = ROLE[role];
  const white: RGB = [255, 255, 255];
  return (v) => {
    const t = Math.pow(Math.min(1, Math.max(0, v / scale)), 0.55);
    return t < 0.7 ? mix(ZERO, pos, t / 0.7) : mix(pos, white, (t - 0.7) / 0.3);
  };
}

export function paintMat(m: Mat, transposed: boolean, color: (v: number) => RGB): Paint {
  return transposed ? (c, r) => color(m.data[c * m.cols + r]) : (c, r) => color(m.data[r * m.cols + c]);
}

/** A baked texture drained of colour and dimmed: how a block looks when the current pass does not touch it. */
export function greyed(tex: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(tex.length);
  for (let i = 0; i < tex.length; i += 4) {
    const l = 0.3 * tex[i] + 0.59 * tex[i + 1] + 0.11 * tex[i + 2];
    out[i] = 30 + l * 0.3;
    out[i + 1] = 34 + l * 0.3;
    out[i + 2] = 44 + l * 0.32;
    out[i + 3] = 255;
  }
  return out;
}

export function bake(cols: number, rows: number, paint: Paint): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(cols * rows * 4);
  let o = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const [R, G, B] = paint(c, r);
      out[o++] = R;
      out[o++] = G;
      out[o++] = B;
      out[o++] = 255;
    }
  }
  return out;
}
