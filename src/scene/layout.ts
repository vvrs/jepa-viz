/**
 * Where every tensor sits. Pure data in, pure data out: the renderer draws whatever this returns.
 *
 * Layout coordinates: x to the right, y down the page, one unit per cell.
 *
 * Each network is a row. Its residual stream runs left to right along the row's centre line. In every
 * layer, attention hangs below the line and the MLP rises above it, each a U that leaves the stream
 * and rejoins it. Tokens always run along x and channels along y, and weights sit to the left of the
 * block they produce. `docs/adr/0004` records why the flow is horizontal.
 */
import type { BlockResult, EncoderTrace, JepaTrace, LayerTrace } from "../model/jepa";
import { mat, type Mat } from "../model/mat";
import type { InferenceTrace } from "../model/inference";
import type { EncoderWeights, LayerWeights, Model } from "../model/weights";
import { bake, diverging, hex, paintMat, robustScale, ROLE, sequential, TARGET_TINTS, ZERO, type Paint, type RGB, type Role } from "./colors";

export type Axis =
  | { kind: "token"; tokens: number[] }
  | { kind: "index"; name: string; describe?: (i: number) => string }
  | { kind: "pixel" };

export interface BlockSpec {
  id: string;
  label: string;
  title: string;
  note: string;
  role: Role;
  x: number;
  y: number;
  cols: number;
  rows: number;
  /** RGBA, cols x rows, top row first. */
  tex: Uint8Array<ArrayBuffer>;
  value?: (col: number, row: number) => number;
  describe?: (col: number, row: number) => string;
  colAxis: Axis;
  rowAxis: Axis;
  /** Reveal order: the walkthrough shows a block once its stage is reached. */
  stage: number;
  seq: number;
  /** Faint separator every n cells along [x, y]; 0 for none. */
  group: [number, number];
  /** One separator after this many cells along [x, y]; 0 for none. */
  split: [number, number];
  image?: { mask: Uint8Array<ArrayBuffer>; grid: number; patch: number };
  /** What the cell's number is, when it is not the tensor's own value: "d loss / d cell", "change since start". */
  unit?: string;
  /** Set when the current pass leaves this block untouched; says why. The block is drawn grey. */
  inert?: string;
}

export interface ArrowSpec {
  points: [number, number][];
  role: Role;
  /** Ids of the blocks it joins. The arrow fades when either one is hidden or out of focus. */
  from: string;
  to: string;
}

export interface HeadingSpec {
  text: string;
  x: number;
  y: number;
  level: 1 | 2;
  role: Role;
  /** Id prefix of the blocks it names. The heading shows only while one of them is lit. */
  of: string;
}

export interface Layout {
  blocks: BlockSpec[];
  arrows: ArrowSpec[];
  headings: HeadingSpec[];
  /** True for the backward pass: blocks are revealed from right to left, last-built first. */
  reverse?: boolean;
}

/** Reveal stages, in the order the walkthrough tells the story. */
export const STAGE = {
  image: 0,
  masks: 1,
  patches: 2,
  position: 3,
  layerNorm: 4,
  qkv: 5,
  attention: 6,
  attnOut: 7,
  mlp: 8,
  contextRest: 9,
  target: 10,
  predictorIn: 11,
  predictorLayers: 12,
  predictorOut: 13,
  loss: 14,
} as const;

const GAP = 5; // between a block and its own weights
const ROW = 14; // between consecutive rows of one computation
const SLOT = 12; // between side-by-side slots
const SECTION = 34;
const BETWEEN = 80; // clear space between the context row and the target row

const weightTexCache = new Map<string, Uint8Array<ArrayBuffer>>();

/** Weight textures are baked once and reused. Call this whenever the weights themselves change. */
export function clearWeightTextures(): void {
  weightTexCache.clear();
}

interface Common {
  role: Role;
  stage: number;
  title: string;
  note: string;
}

class Builder {
  blocks: BlockSpec[] = [];
  arrows: ArrowSpec[] = [];
  headings: HeadingSpec[] = [];

  push(b: Omit<BlockSpec, "seq" | "group" | "split"> & { group?: [number, number]; split?: [number, number] }): BlockSpec {
    const spec: BlockSpec = { group: [0, 0], split: [0, 0], ...b, seq: this.blocks.length };
    this.blocks.push(spec);
    return spec;
  }

  /** Activation [T, C]: one column per token, one row per channel. */
  act(
    id: string,
    label: string,
    m: Mat,
    x: number,
    y: number,
    tokens: number[],
    o: Common & { rowName?: string; rowGroup?: number; splitCol?: number; scale?: number; rowDescribe?: (i: number) => string },
  ): BlockSpec {
    const color = diverging(o.role, o.scale ?? robustScale(m.data));
    return this.push({
      id,
      label,
      title: o.title,
      note: o.note,
      role: o.role,
      stage: o.stage,
      x,
      y,
      cols: m.rows,
      rows: m.cols,
      tex: bake(m.rows, m.cols, paintMat(m, true, color)),
      value: (c, r) => m.data[c * m.cols + r],
      colAxis: { kind: "token", tokens },
      rowAxis: { kind: "index", name: o.rowName ?? "channel", describe: o.rowDescribe },
      group: [0, o.rowGroup ?? 0],
      split: [o.splitCol ?? 0, 0],
    });
  }

  /** Weight [out, in]: one column per input, one row per output, so rows line up with the block it produces. */
  weight(
    id: string,
    label: string,
    m: Mat,
    x: number,
    y: number,
    o: Common & { colName: string; rowName: string; rowGroup?: number; colGroup?: number; paint?: Paint },
  ): BlockSpec {
    let tex = weightTexCache.get(id);
    if (!tex) {
      tex = bake(m.cols, m.rows, o.paint ?? paintMat(m, false, diverging("weight", robustScale(m.data))));
      weightTexCache.set(id, tex);
    }
    return this.push({
      id,
      label,
      title: o.title,
      note: o.note,
      role: "weight",
      stage: o.stage,
      x,
      y,
      cols: m.cols,
      rows: m.rows,
      tex,
      value: (c, r) => m.data[r * m.cols + c],
      colAxis: { kind: "index", name: o.colName },
      rowAxis: { kind: "index", name: o.rowName },
      group: [o.colGroup ?? 0, o.rowGroup ?? 0],
    });
  }

  /**
   * Arrow from a to b. Straight when the two blocks face each other; otherwise one bend:
   * "vh" leaves a vertically and enters b from the side, "hv" leaves a sideways and enters b from above or below.
   */
  flow(a: BlockSpec, b: BlockSpec, role: Role, bend: "vh" | "hv" = "vh"): void {
    const xLo = Math.max(a.x, b.x);
    const xHi = Math.min(a.x + a.cols, b.x + b.cols);
    const yLo = Math.max(a.y, b.y);
    const yHi = Math.min(a.y + a.rows, b.y + b.rows);
    const below = b.y >= a.y + a.rows;
    const right = b.x >= a.x + a.cols;
    const exitY = below ? a.y + a.rows : a.y;
    const enterY = below ? b.y : b.y + b.rows;
    const exitX = right ? a.x + a.cols : a.x;
    const enterX = right ? b.x : b.x + b.cols;
    const ends = { role, from: a.id, to: b.id };
    if (xHi > xLo) {
      const x = (xLo + xHi) / 2;
      this.arrows.push({ points: [[x, exitY], [x, enterY]], ...ends });
    } else if (yHi > yLo) {
      const y = (yLo + yHi) / 2;
      this.arrows.push({ points: [[exitX, y], [enterX, y]], ...ends });
    } else if (bend === "vh") {
      const x = a.x + a.cols / 2;
      const y = b.y + b.rows / 2;
      this.arrows.push({ points: [[x, exitY], [x, y], [enterX, y]], ...ends });
    } else {
      const x = b.x + b.cols / 2;
      const y = a.y + a.rows / 2;
      this.arrows.push({ points: [[exitX, y], [x, y], [x, enterY]], ...ends });
    }
  }
}

const column = (v: Float32Array): Mat => mat(v.length, 1, v);

/** γ and β side by side, each on its own scale: γ sits near 1, β near 0. */
function normParams(g: Float32Array, b: Float32Array): { m: Mat; paint: Paint } {
  const m = mat(g.length, 2);
  for (let i = 0; i < g.length; i++) {
    m.data[i * 2] = g[i];
    m.data[i * 2 + 1] = b[i];
  }
  const cg = diverging("weight", robustScale(g));
  const cb = diverging("weight", robustScale(b));
  return { m, paint: (c, r) => (c === 0 ? cg(g[r]) : cb(b[r])) };
}


/** A weight matrix and its bias, placed to the left of the block they produce so their rows line up. */
function weightsLeft(
  b: Builder,
  out: BlockSpec,
  o: { id: string; label: string; w: Mat; bias: Float32Array; stage: number; title: string; note: string; colName: string; rowName: string; rowGroup?: number; colGroup?: number },
): void {
  const bx = out.x - GAP - 1;
  b.weight(`${o.id}B`, "b", column(o.bias), bx, out.y, {
    role: "weight",
    stage: o.stage,
    title: `${o.title} bias`,
    note: "One number per output row, added to every token.",
    colName: "bias",
    rowName: o.rowName,
    rowGroup: o.rowGroup,
  });
  b.weight(`${o.id}W`, o.label, o.w, bx - 1.5 - o.w.cols, out.y, {
    role: "weight",
    stage: o.stage,
    title: `${o.title} weights`,
    note: o.note,
    colName: o.colName,
    rowName: o.rowName,
    rowGroup: o.rowGroup,
    colGroup: o.colGroup,
  });
}

function normParamsLeft(b: Builder, out: BlockSpec, id: string, g: Float32Array, bias: Float32Array, stage: number, title: string, rowName = "channel"): void {
  const np = normParams(g, bias);
  b.weight(id, "γ β", np.m, out.x - GAP - 2, out.y, {
    role: "weight",
    stage,
    title: `${title} parameters`,
    note: "Learned scale γ (left column) and offset β (right column), one per channel.",
    colName: "γ | β",
    rowName,
    paint: np.paint,
  });
}

interface LayerArgs {
  id: string;
  name: string;
  role: Role;
  tokens: number[];
  heads: number;
  /** y of the residual stream's centre line. */
  yc: number;
  /** The residual-stream block this layer reads. Its x is where the layer starts. */
  prev: BlockSpec;
  trace: LayerTrace;
  w: LayerWeights;
  stages: { ln: number; qkv: number; attn: number; out: number; mlp: number };
  splitCol: number;
}

/** Vertical room a layer needs on each side of the centre line. */
function layerExtent(T: number, C: number, H: number, heads: number): { above: number; below: number } {
  return {
    above: C / 2 + 2 * ROW + C + H,
    below: C / 2 + 2 * ROW + C + Math.max(3 * C + 2 * (GAP + 1), heads * (T + GAP) - GAP),
  };
}

function layer(b: Builder, a: LayerArgs): BlockSpec {
  const { trace: lt, w, role, tokens, id, name, stages, prev } = a;
  const T = prev.cols;
  const C = lt.ln1.cols;
  const H = lt.fc1.cols;
  const A = C / a.heads;
  const yT = a.yc - C / 2;
  const yB = a.yc + C / 2;
  const x0 = prev.x;
  // between two columns there must be room for a C-wide weight matrix and its bias
  const x1 = x0 + T + Math.max(SLOT + T + SLOT, C + 2.5 + 2 * GAP + SLOT);
  const x2 = x1 + T + SLOT + H + 2.5 + GAP;
  const headName = (i: number) => `head ${Math.floor(i / A) + 1}, dim ${i % A}`;
  const base = { role, splitCol: a.splitCol };

  // ---- below the line: self-attention
  const ln1 = b.act(`${id}.ln1`, "layer norm", lt.ln1, x0, yB + ROW, tokens, {
    ...base,
    stage: stages.ln,
    title: `${name} · layer norm 1`,
    note: "Each token's vector is shifted to mean 0 and scaled to variance 1, then multiplied by γ and offset by β.",
  });
  normParamsLeft(b, ln1, `${id}.ln1p`, w.ln1g, w.ln1b, stages.ln, `${name} · layer norm 1`);
  b.flow(prev, ln1, role);

  const parts = [
    ["q", "Q  queries", lt.q, w.wq, w.bq, "What each token is looking for."],
    ["k", "K  keys", lt.k, w.wk, w.bk, "What each token offers to be found by."],
    ["v", "V  values", lt.v, w.wv, w.bv, "What each token hands over once it is attended to."],
  ] as const;
  const yQ = yB + ROW + C + ROW;
  const qkv = parts.map(([key, label, m, wm, bias, what], i) => {
    const blk = b.act(`${id}.${key}`, label, m, x0, yQ + i * (C + GAP + 1), tokens, {
      ...base,
      stage: stages.qkv,
      rowGroup: A,
      rowDescribe: headName,
      title: `${name} · ${label.replace(/\s+/, " — ")}`,
      note: `${what} A linear map of the normalised tokens; the ${C} channels split into ${a.heads} heads of ${A}.`,
    });
    weightsLeft(b, blk, {
      id: `${id}.${key}`,
      label: `W${key}`,
      w: wm,
      bias,
      stage: stages.qkv,
      title: `${name} · ${key.toUpperCase()}`,
      note: `Row r holds the weights that turn a ${C}-channel token into output channel r.`,
      colName: "input channel",
      rowName: "output channel",
      rowGroup: A,
    });
    return blk;
  });
  b.flow(ln1, qkv[0], role);

  const heads = lt.attn.map((m, h) => {
    // scaled to the map's own peak: with 64 tokens, even a focused head rarely puts more than a fifth on one
    const color = sequential(role, Math.max(2 / T, m.data.reduce((p, v) => Math.max(p, v), 0)));
    return b.push({
      id: `${id}.attn.h${h}`,
      label: `attention · head ${h + 1}`,
      title: `${name} · attention, head ${h + 1}`,
      note: "softmax(q·k / √d). Each column is one token; reading down it shows how that token spreads its attention over all tokens. Every column sums to 1. Brightness is relative to this map's largest weight.",
      role,
      stage: stages.attn,
      x: x0 + T + SLOT,
      y: yQ + h * (T + GAP),
      cols: T,
      rows: T,
      tex: bake(T, T, paintMat(m, true, color)),
      value: (c, r) => m.data[c * T + r],
      colAxis: { kind: "token", tokens },
      rowAxis: { kind: "token", tokens },
      split: [a.splitCol, a.splitCol],
    });
  });
  b.flow(qkv[0], heads[0], role);

  const mixed = b.act(`${id}.mixed`, "attended values", lt.mixed, x1, yQ, tokens, {
    ...base,
    stage: stages.out,
    rowGroup: A,
    rowDescribe: headName,
    title: `${name} · attended values`,
    note: "For each token and head: the attention-weighted average of every token's V. Heads are stacked back into one vector.",
  });
  const attnOut = b.act(`${id}.attnOut`, "attention output", lt.attnOut, x1, yB + ROW, tokens, {
    ...base,
    stage: stages.out,
    title: `${name} · attention output`,
    note: "A linear map mixes the heads together. This is what attention adds to the residual stream.",
  });
  weightsLeft(b, attnOut, {
    id: `${id}.proj`,
    label: "W proj",
    w: w.projW,
    bias: w.projB,
    stage: stages.out,
    title: `${name} · attention projection`,
    note: "Mixes the concatenated heads back into the residual stream's channels.",
    colName: "input channel",
    rowName: "output channel",
    colGroup: A,
  });
  const res1 = b.act(`${id}.res1`, "+ attention", lt.res1, x1, yT, tokens, {
    ...base,
    stage: stages.out,
    title: `${name} · residual stream after attention`,
    note: "The layer's input plus the attention output. Tokens have now exchanged information.",
  });
  b.flow(heads[0], mixed, role);
  b.flow(mixed, attnOut, role);
  b.flow(attnOut, res1, role);
  b.flow(prev, res1, role);

  // ---- above the line: the MLP
  const ln2 = b.act(`${id}.ln2`, "layer norm", lt.ln2, x1, yT - ROW - C, tokens, {
    ...base,
    stage: stages.mlp,
    title: `${name} · layer norm 2`,
    note: "Normalises each token again before the MLP.",
  });
  normParamsLeft(b, ln2, `${id}.ln2p`, w.ln2g, w.ln2b, stages.mlp, `${name} · layer norm 2`);
  const fc1 = b.act(`${id}.fc1`, "MLP hidden", lt.fc1, x1, ln2.y - ROW - H, tokens, {
    ...base,
    stage: stages.mlp,
    rowName: "hidden unit",
    title: `${name} · MLP hidden layer, before activation`,
    note: `Each token is expanded from ${C} to ${H} numbers. Tokens do not talk to each other here.`,
  });
  weightsLeft(b, fc1, {
    id: `${id}.fc1`,
    label: "W fc1",
    w: w.fc1W,
    bias: w.fc1B,
    stage: stages.mlp,
    title: `${name} · MLP first layer`,
    note: `${H} hidden units, each a weighted sum of the ${C} channels.`,
    colName: "input channel",
    rowName: "hidden unit",
  });
  const act = b.act(`${id}.act`, "after GELU", lt.act, x2, fc1.y, tokens, {
    ...base,
    stage: stages.mlp,
    rowName: "hidden unit",
    title: `${name} · MLP hidden layer, after GELU`,
    note: "GELU passes positive values almost unchanged and squashes negative ones toward zero. Compare with the block to its left.",
  });
  const mlpOut = b.act(`${id}.mlpOut`, "MLP output", lt.mlpOut, x2, ln2.y, tokens, {
    ...base,
    stage: stages.mlp,
    title: `${name} · MLP output`,
    note: `Back down from ${H} hidden units to ${C} channels. This is what the MLP adds to the residual stream.`,
  });
  weightsLeft(b, mlpOut, {
    id: `${id}.fc2`,
    label: "W fc2",
    w: w.fc2W,
    bias: w.fc2B,
    stage: stages.mlp,
    title: `${name} · MLP second layer`,
    note: `Each output channel is a weighted sum of the ${H} hidden units.`,
    colName: "hidden unit",
    rowName: "output channel",
  });
  const res2 = b.act(`${id}.res2`, "+ MLP", lt.res2, x2, yT, tokens, {
    ...base,
    stage: stages.mlp,
    title: `${name} · output`,
    note: "Residual stream after attention and MLP. It feeds the next layer.",
  });
  b.flow(res1, ln2, role);
  b.flow(ln2, fc1, role);
  b.flow(fc1, act, role);
  b.flow(act, mlpOut, role);
  b.flow(mlpOut, res2, role);
  b.flow(res1, res2, role);
  b.headings.push({ text: name.split(" · ")[1], x: (x1 + x2 + T) / 2, y: fc1.y - 10, level: 2, role, of: id });
  return res2;
}

const CHANNEL_TINT: RGB[] = [hex("#ff6161"), hex("#62e07f"), hex("#5c9dff")];

function imageBlock(
  b: Builder,
  model: Model,
  rgb: Uint8Array,
  o: { id: string; label: string; title: string; note: string; x: number; y: number; stage: number; role: Role; visible?: Set<number>; mask: Uint8Array<ArrayBuffer> },
): BlockSpec {
  const s = model.config.image_size;
  const p = model.config.patch_size;
  const patchOf = (c: number, r: number) => Math.floor(r / p) * model.grid + Math.floor(c / p);
  const paint: Paint = (c, r) => {
    const i = (r * s + c) * 3;
    const k = !o.visible || o.visible.has(patchOf(c, r)) ? 1 : 0.1;
    return [rgb[i] * k, rgb[i + 1] * k, rgb[i + 2] * k];
  };
  return b.push({
    id: o.id,
    label: o.label,
    title: o.title,
    note: o.note,
    role: o.role,
    stage: o.stage,
    x: o.x,
    y: o.y,
    cols: s,
    rows: s,
    tex: bake(s, s, paint),
    describe: (c, r) => {
      const i = (r * s + c) * 3;
      return `RGB ${rgb[i]}, ${rgb[i + 1]}, ${rgb[i + 2]}`;
    },
    colAxis: { kind: "pixel" },
    rowAxis: { kind: "pixel" },
    image: { mask: o.mask, grid: model.grid, patch: p },
  });
}

function patchMask(n: number, fill: (patch: number) => [RGB, number] | null): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const f = fill(i);
    if (f) out.set([f[0][0], f[0][1], f[0][2], Math.round(f[1] * 255)], i * 4);
  }
  return out;
}

/** Image to input tokens, left to right along the centre line. Returns the tokens block. */
function encoderStem(b: Builder, model: Model, key: string, w: EncoderWeights, role: Role, trace: EncoderTrace, view: BlockSpec, yc: number, stage: { patches: number; position: number }, name: string): BlockSpec {
  const C = model.config.enc_dim;
  const T = trace.tokens.length;
  const pp = model.config.patch_size ** 2;
  const { image_mean: mean, image_std: std } = model.manifest;
  const yT = yc - C / 2;

  const px = trace.pixels;
  const pixels = b.push({
    id: `${key}.stem.pixels`,
    label: "patches, flattened",
    title: `${name} · patches as vectors`,
    note: `Each patch is unrolled into ${model.patchDim} numbers: its ${pp} red values, then green, then blue.`,
    role,
    stage: stage.patches,
    x: 0,
    y: yc - px.cols / 2,
    cols: px.rows,
    rows: px.cols,
    tex: bake(px.rows, px.cols, (c, r) => {
      const ch = Math.floor(r / pp);
      const raw = Math.min(1, Math.max(0, px.data[c * px.cols + r] * std[ch] + mean[ch]));
      const tint = CHANNEL_TINT[ch];
      return [ZERO[0] + (tint[0] - ZERO[0]) * raw, ZERO[1] + (tint[1] - ZERO[1]) * raw, ZERO[2] + (tint[2] - ZERO[2]) * raw];
    }),
    value: (c, r) => px.data[c * px.cols + r],
    colAxis: { kind: "token", tokens: trace.tokens },
    rowAxis: { kind: "index", name: "pixel value", describe: (i) => `${"RGB"[Math.floor(i / pp)]} of pixel ${i % pp}` },
    group: [0, pp],
  });
  b.flow(view, pixels, role);

  const embed = b.act(`${key}.stem.embed`, "patch embedding", trace.patchEmbed, pixels.x + T + SLOT + model.patchDim + 2.5 + GAP, yT, trace.tokens, {
    role,
    stage: stage.patches,
    title: `${name} · patch embedding`,
    note: `One linear map turns each ${model.patchDim}-number patch into a ${C}-channel token.`,
  });
  weightsLeft(b, embed, {
    id: `${key}.stem.patch`,
    label: "W patch",
    w: w.patchW,
    bias: w.patchB,
    stage: stage.patches,
    title: `${name} · patch embedding`,
    note: `Each row is a ${model.config.patch_size}×${model.config.patch_size} RGB filter laid flat. Its dot product with a patch gives one channel of that patch's token.`,
    colName: "pixel value",
    rowName: "channel",
    colGroup: pp,
  });
  b.flow(pixels, embed, role);

  const pos = b.act(`${key}.stem.pos`, "position", trace.pos, embed.x, yT - ROW - C, trace.tokens, {
    role: "weight",
    stage: stage.position,
    title: `${name} · position embedding`,
    note: "Fixed sine and cosine waves of the patch's row and column. Not learned. Without it the encoder could not tell where a patch came from.",
  });
  const input = b.act(`${key}.stem.input`, "tokens", trace.input, embed.x + T + SLOT + 8, yT, trace.tokens, {
    role,
    stage: stage.position,
    title: `${name} · input tokens`,
    note: "Patch embedding plus position embedding. This starts the residual stream that every layer adds to.",
  });
  b.flow(embed, input, role);
  b.flow(pos, input, "weight", "hv");
  return input;
}

export function buildLayout(model: Model, trace: JepaTrace, rgb: Uint8Array, selected: number): Layout {
  const b = new Builder();
  const cfg = model.config;
  const N = model.numPatches;
  const S = cfg.image_size;
  const C = cfg.enc_dim;
  const Cp = cfg.pred_dim;
  const masks = trace.masks;
  const block: BlockResult = trace.blocks[selected];
  const pt = block.predictor;
  const Nc = masks.context.length;
  const Nt = pt.targetTokens.length;
  const Tp = Nc + Nt;

  // ---- two rows: context encoder and predictor on top, target encoder underneath
  const ctxExt = layerExtent(Nc, C, C * cfg.mlp_ratio, cfg.enc_heads);
  const predExt = layerExtent(Tp, Cp, Cp * cfg.mlp_ratio, cfg.pred_heads);
  const tgtExt = layerExtent(N, C, C * cfg.mlp_ratio, cfg.enc_heads);
  const ycC = 0;
  const ycT = Math.max(ctxExt.below, predExt.below) + BETWEEN + tgtExt.above;
  const yMid = (Math.max(ctxExt.below, predExt.below) + ycT - tgtExt.above) / 2;

  // ---- the image, and what each encoder is shown of it
  const contextSet = new Set(masks.context);
  const blockOf = (p: number) => (masks.targets[selected].includes(p) ? selected : masks.targets.findIndex((t) => t.includes(p)));
  const tint = (k: number) => TARGET_TINTS[k % TARGET_TINTS.length];
  const cTint = ROLE.context.pos;
  const ix = -S - 96;
  const source = imageBlock(b, model, rgb, {
    id: "img.source",
    label: "input image",
    title: "Input image",
    note: `${S}×${S} pixels, three colour values each. Outlines mark the ${model.grid}×${model.grid} patches: teal for context, warm for the target blocks.`,
    x: ix,
    y: yMid - S / 2,
    stage: STAGE.image,
    role: "image",
    mask: patchMask(N, (p) => {
      const k = blockOf(p);
      if (k >= 0) return [tint(k), k === selected ? 1 : 0.55];
      return contextSet.has(p) ? [cTint, 0.6] : null;
    }),
  });
  const ctxView = imageBlock(b, model, rgb, {
    id: "img.ctx",
    label: "what the context encoder sees",
    title: "What the context encoder sees",
    note: `Only the ${Nc} context patches. Everything else is dropped before the network runs, so it costs nothing.`,
    x: ix,
    y: source.y - S - 40,
    stage: STAGE.masks,
    role: "context",
    visible: contextSet,
    mask: patchMask(N, (p) => (contextSet.has(p) ? [cTint, 0.75] : null)),
  });
  const tgtView = imageBlock(b, model, rgb, {
    id: "img.tgt",
    label: "what the target encoder sees",
    title: "What the target encoder sees",
    note: "All of it. The outlined block is the one the predictor must fill in.",
    x: ix,
    y: source.y + S + 40,
    stage: STAGE.masks,
    role: "target",
    mask: patchMask(N, (p) => {
      const k = blockOf(p);
      return k >= 0 ? [tint(k), k === selected ? 1 : 0.35] : null;
    }),
  });
  b.flow(source, ctxView, "context");
  b.flow(source, tgtView, "target");
  b.headings.push({ text: "Context encoder", x: 60, y: ycC - model.patchDim / 2 - 12, level: 1, role: "context", of: "ctx" });
  b.headings.push({ text: "Target encoder", x: 60, y: ycT - model.patchDim / 2 - 12, level: 1, role: "target", of: "tgt" });

  // ---- the two encoders
  let cPrev = encoderStem(b, model, "ctx", model.context, "context", trace.context, ctxView, ycC, { patches: STAGE.patches, position: STAGE.position }, "Context encoder");
  let tPrev = encoderStem(b, model, "tgt", model.target, "target", trace.target, tgtView, ycT, { patches: STAGE.target, position: STAGE.target }, "Target encoder");
  const all = (s: number) => ({ ln: s, qkv: s, attn: s, out: s, mlp: s });
  for (let l = 0; l < cfg.enc_depth; l++) {
    cPrev = layer(b, {
      id: `ctx.L${l}`,
      name: `Context encoder · layer ${l + 1}`,
      role: "context",
      tokens: trace.context.tokens,
      heads: cfg.enc_heads,
      yc: ycC,
      prev: cPrev,
      trace: trace.context.layers[l],
      w: model.context.layers[l],
      stages: l === 0 ? { ln: STAGE.layerNorm, qkv: STAGE.qkv, attn: STAGE.attention, out: STAGE.attnOut, mlp: STAGE.mlp } : all(STAGE.contextRest),
      splitCol: 0,
    });
    tPrev = layer(b, {
      id: `tgt.L${l}`,
      name: `Target encoder · layer ${l + 1}`,
      role: "target",
      tokens: trace.target.tokens,
      heads: cfg.enc_heads,
      yc: ycT,
      prev: tPrev,
      trace: trace.target.layers[l],
      w: model.target.layers[l],
      stages: all(STAGE.target),
      splitCol: 0,
    });
  }

  const cOut = b.act("ctx.out", "context embeddings", trace.context.out, cPrev.x + Nc + SLOT + 8, ycC - C / 2, trace.context.tokens, {
    role: "context",
    stage: STAGE.contextRest,
    title: "Context embeddings",
    note: `The context encoder's output after a final layer norm: one ${C}-channel vector per visible patch. On a trained model, this is the representation you keep.`,
  });
  normParamsLeft(b, cOut, "ctx.normp", model.context.normG, model.context.normB, STAGE.contextRest, "Context encoder · final layer norm");
  b.flow(cPrev, cOut, "context");

  const tOut = b.act("tgt.out", "encoder output", trace.target.out, tPrev.x + N + SLOT + 8, ycT - C / 2, trace.target.tokens, {
    role: "target",
    stage: STAGE.target,
    title: "Target encoder output",
    note: `One vector per patch, for all ${N} patches, because this encoder saw the whole image.`,
  });
  normParamsLeft(b, tOut, "tgt.normp", model.target.normG, model.target.normB, STAGE.target, "Target encoder · final layer norm");
  b.flow(tPrev, tOut, "target");
  const tNormed = b.act("tgt.normed", "normalised: the answers", trace.targetNormed, tOut.x + N + SLOT + 6, ycT - C / 2, trace.target.tokens, {
    role: "target",
    stage: STAGE.target,
    title: "Target embeddings, normalised",
    note: "A plain layer norm with no learned parameters. The columns of the selected target block are what the predictor has to reproduce.",
  });
  b.flow(tOut, tNormed, "target");

  // ---- predictor, continuing the top row
  const pw = model.predictor;
  const pT = ycC - Cp / 2;
  const embedded = b.act("pred.stem.embedded", "context, narrowed", pt.embedded, cOut.x + Nc + SECTION + C + 2.5 + GAP, pT, pt.contextTokens, {
    role: "predictor",
    stage: STAGE.predictorIn,
    title: "Predictor · context embeddings, projected",
    note: `A linear map takes each context embedding from ${C} channels down to the predictor's ${Cp}.`,
  });
  weightsLeft(b, embedded, {
    id: "pred.stem.embed",
    label: "W embed",
    w: pw.embedW,
    bias: pw.embedB,
    stage: STAGE.predictorIn,
    title: "Predictor · input projection",
    note: `${C} encoder channels in, ${Cp} predictor channels out.`,
    colName: "encoder channel",
    rowName: "predictor channel",
  });
  b.flow(cOut, embedded, "context");
  b.headings.push({ text: "Predictor", x: embedded.x + Nc / 2, y: ycC - C / 2 - 2 * Cp - 3 * ROW, level: 1, role: "predictor", of: "pred" });

  const pIn = b.act("pred.stem.input", "predictor tokens", pt.input, embedded.x + Nc + SLOT + 8, pT, pt.tokens, {
    role: "predictor",
    stage: STAGE.predictorIn,
    splitCol: Nc,
    title: "Predictor · input tokens",
    note: `Left of the divider: the ${Nc} context tokens plus position. Right: the ${Nt} mask tokens plus position.`,
  });
  const ctxPos = b.act("pred.stem.ctxPos", "position", pt.contextPos, pIn.x - 2, pT - ROW - Cp, pt.contextTokens, {
    role: "weight",
    stage: STAGE.predictorIn,
    title: "Predictor · position embedding of the context patches",
    note: "The same fixed sine-cosine code, at the predictor's width.",
  });
  const tgtPos = b.act("pred.stem.tgtPos", "position", pt.targetPos, pIn.x + Nc + 2, pT - ROW - Cp, pt.targetTokens, {
    role: "weight",
    stage: STAGE.predictorIn,
    title: "Predictor · position embedding of the target patches",
    note: "This is the only thing that tells one mask token from another: where in the image it has to predict.",
  });
  const maskRep = b.act("pred.stem.mask", "mask tokens", pt.maskRepeated, tgtPos.x, tgtPos.y - GAP - 2 - Cp, pt.targetTokens, {
    role: "predictor",
    stage: STAGE.predictorIn,
    title: "Predictor · mask tokens",
    note: `One learned vector, copied once per target patch. It carries no image content: it is a blank asking "what belongs here?"`,
  });
  b.weight("pred.stem.maskToken", "mask token", column(pw.maskToken), maskRep.x + Nt + GAP, maskRep.y, {
    role: "weight",
    stage: STAGE.predictorIn,
    title: "Predictor · the mask token",
    note: `A single learned vector of ${Cp} numbers, shared by every masked position.`,
    colName: "the token",
    rowName: "predictor channel",
  });
  b.flow(embedded, pIn, "predictor");
  b.flow(ctxPos, pIn, "weight");
  b.flow(maskRep, tgtPos, "predictor");
  b.flow(tgtPos, pIn, "predictor");

  let pPrev = pIn;
  for (let l = 0; l < cfg.pred_depth; l++) {
    pPrev = layer(b, {
      id: `pred.L${l}`,
      name: `Predictor · layer ${l + 1}`,
      role: "predictor",
      tokens: pt.tokens,
      heads: cfg.pred_heads,
      yc: ycC,
      prev: pPrev,
      trace: pt.layers[l],
      w: pw.layers[l],
      stages: all(STAGE.predictorLayers),
      splitCol: Nc,
    });
  }
  const pNormed = b.act("pred.normed", "final layer norm", pt.normed, pPrev.x + Tp + SLOT + 8, pT, pt.tokens, {
    role: "predictor",
    stage: STAGE.predictorOut,
    splitCol: Nc,
    title: "Predictor · output, normalised",
    note: "Only the mask-token columns on the right are kept. The context columns have done their job.",
  });
  normParamsLeft(b, pNormed, "pred.normp", pw.normG, pw.normB, STAGE.predictorOut, "Predictor · final layer norm", "predictor channel");
  b.flow(pPrev, pNormed, "predictor");

  // ---- where the two rows meet: prediction, error, target, side by side between the rows
  const shared = Math.max(robustScale(pt.predicted.data), robustScale(block.target.data));
  const xF = Math.max(pNormed.x + Tp, tNormed.x + N) + SECTION + Cp + 2.5 + GAP + 20;
  const yF = yMid - C / 2;
  const predicted = b.act("pred.predicted", "predicted", pt.predicted, xF, yF, pt.targetTokens, {
    role: "predictor",
    stage: STAGE.predictorOut,
    scale: shared,
    title: "Predicted embeddings",
    note: `A linear map takes the mask tokens back up to ${C} channels. This is the predictor's guess at the target embeddings, made without seeing those patches.`,
  });
  weightsLeft(b, predicted, {
    id: "pred.proj",
    label: "W out",
    w: pw.projW,
    bias: pw.projB,
    stage: STAGE.predictorOut,
    title: "Predictor · output projection",
    note: `${Cp} predictor channels in, ${C} encoder channels out.`,
    colName: "predictor channel",
    rowName: "encoder channel",
  });
  b.flow(pNormed, predicted, "predictor", "hv");

  const errColor = sequential("loss", Math.max(0.05, robustScale(block.error.data)));
  const error = b.push({
    id: "loss.error",
    label: "error",
    title: "Error, per cell",
    note: `Smooth-L1 distance between prediction and target. Its average is the loss: ${block.loss.toFixed(4)} for this block. Darker is better.`,
    role: "loss",
    stage: STAGE.loss,
    x: xF + Nt + SLOT + 4,
    y: yF,
    cols: Nt,
    rows: C,
    tex: bake(Nt, C, paintMat(block.error, true, errColor)),
    value: (c, r) => block.error.data[c * C + r],
    colAxis: { kind: "token", tokens: pt.targetTokens },
    rowAxis: { kind: "index", name: "channel" },
  });
  const cosColor = sequential("context", 1);
  b.push({
    id: "loss.cos",
    label: "cosine",
    title: "Cosine similarity, per target patch",
    note: "1 means the predicted vector points exactly the same way as the target. Brighter is better.",
    role: "loss",
    stage: STAGE.loss,
    x: error.x,
    y: yF + C + GAP,
    cols: Nt,
    rows: 3,
    tex: bake(Nt, 3, (c) => cosColor(block.cosine[c])),
    value: (c) => block.cosine[c],
    colAxis: { kind: "token", tokens: pt.targetTokens },
    rowAxis: { kind: "index", name: "similarity", describe: () => "prediction vs target" },
  });
  const targets = b.act("loss.targets", "target", block.target, error.x + Nt + SLOT + 4, yF, pt.targetTokens, {
    role: "target",
    stage: STAGE.loss,
    scale: shared,
    title: "Target embeddings for this block",
    note: "The target encoder's normalised output at the target block's patches. Same colour scale as the prediction, so the two can be compared by eye.",
  });
  b.flow(predicted, error, "predictor");
  b.flow(targets, error, "target");
  b.flow(tNormed, targets, "target", "hv");
  b.headings.push({ text: `Loss ${block.loss.toFixed(3)}`, x: error.x + Nt / 2, y: yF - 12, level: 1, role: "loss", of: "loss" });

  return { blocks: b.blocks, arrows: b.arrows, headings: b.headings };
}

/** Reveal stages of the inference layout. */
export const INFER_STAGE = { image: 0, tokens: 1, layers: 2, output: 3, probe: 4 } as const;

const BAR = 30; // cells in a full probability bar

/**
 * Inference: one encoder on the whole image, then the linear probe. Ids start with `inf`, `enc` and `probe`.
 * `label` is the photo's true class, to mark in the result.
 */
export function buildInferenceLayout(model: Model, inf: InferenceTrace, rgb: Uint8Array, label: string): Layout {
  const b = new Builder();
  const cfg = model.config;
  const N = model.numPatches;
  const S = cfg.image_size;
  const C = cfg.enc_dim;
  const classes = model.manifest.classes;
  const K = classes.length;
  const yc = 0;

  const image = imageBlock(b, model, rgb, {
    id: "inf.img",
    label: "input image",
    title: "Input image",
    note: `All ${N} patches go in. Nothing is hidden, because nothing is being predicted.`,
    x: -S - 60,
    y: yc - S / 2,
    stage: INFER_STAGE.image,
    role: "image",
    mask: patchMask(N, () => [ROLE.target.pos, 0.3]),
  });
  b.headings.push({ text: "Encoder", x: 60, y: yc - model.patchDim / 2 - 12, level: 1, role: "target", of: "enc" });

  let prev = encoderStem(b, model, "enc", model.target, "target", inf.encoder, image, yc, { patches: INFER_STAGE.tokens, position: INFER_STAGE.tokens }, "Encoder");
  for (let l = 0; l < cfg.enc_depth; l++) {
    const s = INFER_STAGE.layers;
    prev = layer(b, {
      id: `enc.L${l}`,
      name: `Encoder · layer ${l + 1}`,
      role: "target",
      tokens: inf.encoder.tokens,
      heads: cfg.enc_heads,
      yc,
      prev,
      trace: inf.encoder.layers[l],
      w: model.target.layers[l],
      stages: { ln: s, qkv: s, attn: s, out: s, mlp: s },
      splitCol: 0,
    });
  }
  const out = b.act("enc.out", "patch embeddings", inf.encoder.out, prev.x + N + SLOT + 8, yc - C / 2, inf.encoder.tokens, {
    role: "target",
    stage: INFER_STAGE.output,
    title: "Patch embeddings",
    note: `The encoder's output: one ${C}-number vector for each of the ${N} patches. This is what the trained model is for. Everything downstream reads these.`,
  });
  normParamsLeft(b, out, "enc.normp", model.target.normG, model.target.normB, INFER_STAGE.output, "Encoder · final layer norm");
  b.flow(prev, out, "target");

  // ---- the probe: average the patches, one linear map, softmax
  const pm = inf.pooled;
  const pooledColor = diverging("target", robustScale(pm.data));
  const pooled = b.push({
    id: "probe.pooled",
    label: "average",
    title: "Image embedding",
    note: `The ${N} patch embeddings averaged into a single ${C}-number vector for the whole image.`,
    role: "target",
    stage: INFER_STAGE.probe,
    x: out.x + N + SECTION,
    y: yc - C / 2,
    cols: 1,
    rows: C,
    tex: bake(1, C, (_c, r) => pooledColor(pm.data[r])),
    value: (_c, r) => pm.data[r],
    colAxis: { kind: "index", name: "mean over patches", describe: () => `mean over all ${N} patches` },
    rowAxis: { kind: "index", name: "channel" },
  });
  b.flow(out, pooled, "target");

  const lm = inf.logits;
  const logitColor = diverging("output", robustScale(lm.data));
  const logits = b.push({
    id: "probe.logits",
    label: "scores",
    title: "Class scores",
    note: "One number per class: the image embedding's dot product with that class's row of probe weights, plus a bias. Higher means more likely.",
    role: "output",
    stage: INFER_STAGE.probe,
    x: pooled.x + 1 + SECTION + C + 2.5 + GAP,
    y: yc - K / 2,
    cols: 1,
    rows: K,
    tex: bake(1, K, (_c, r) => logitColor(lm.data[r])),
    value: (_c, r) => lm.data[r],
    colAxis: { kind: "index", name: "score", describe: () => "score" },
    rowAxis: { kind: "index", name: "class", describe: (i) => classes[i] },
  });
  weightsLeft(b, logits, {
    id: "probe.",
    label: "W probe",
    w: model.probe.w,
    bias: model.probe.b,
    stage: INFER_STAGE.probe,
    title: "Linear probe",
    note: `${K} rows, one per class. These ${K * C + K} numbers are the only ones trained with labels; the encoder stayed frozen.`,
    colName: "channel",
    rowName: "class",
  });
  b.flow(pooled, logits, "output");

  const top = ROLE.output.pos;
  const rest = hex("#5f7d46");
  const probs = b.push({
    id: "probe.probs",
    label: "probabilities",
    title: "Class probabilities",
    note: `Softmax turns the scores into shares that sum to 100%. Each row is a bar: ${BAR} cells would be certainty.`,
    role: "output",
    stage: INFER_STAGE.probe,
    x: logits.x + 1 + SLOT,
    y: yc - K / 2,
    cols: BAR,
    rows: K,
    tex: bake(BAR, K, (c, r) => (c < Math.max(1, Math.round(inf.probs[r] * BAR)) ? (r === inf.top ? top : rest) : ZERO)),
    value: (_c, r) => inf.probs[r],
    describe: (_c, r) => `${classes[r]}: ${(inf.probs[r] * 100).toFixed(1)}%${classes[r] === label ? " (the photo's label)" : ""}`,
    colAxis: { kind: "index", name: "bar" },
    rowAxis: { kind: "index", name: "class", describe: (i) => classes[i] },
  });
  b.flow(logits, probs, "output");
  b.headings.push({ text: `${classes[inf.top]} ${(inf.probs[inf.top] * 100).toFixed(0)}%`, x: probs.x + BAR / 2, y: probs.y - 6, level: 1, role: "output", of: "probe" });

  return { blocks: b.blocks, arrows: b.arrows, headings: b.headings };
}
