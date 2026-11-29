/**
 * The nano I-JEPA forward pass, keeping every intermediate tensor so the scene can draw it.
 * `training/model.py` is the reference; `tests/parity.test.ts` holds the two together.
 */
import { add, concatRows, cosine, gelu, layerNorm, linear, mat, row, sliceCols, takeRows, type Mat } from "./mat";
import type { EncoderWeights, LayerWeights, Model } from "./weights";

/** Which patches each network sees. Every list holds patch indices in raster order. */
export interface Masks {
  context: number[];
  /** One list per target block. The predictor runs once per block. */
  targets: number[][];
}

export interface LayerTrace {
  ln1: Mat;
  /** [T, dim], channels grouped by head. */
  q: Mat;
  k: Mat;
  v: Mat;
  /** One [T, T] matrix per head. Row = the token being updated, column = the token it reads from. */
  attn: Mat[];
  /** Attention-weighted values, heads concatenated: [T, dim]. */
  mixed: Mat;
  attnOut: Mat;
  res1: Mat;
  ln2: Mat;
  fc1: Mat;
  act: Mat;
  mlpOut: Mat;
  res2: Mat;
}

export interface EncoderTrace {
  /** Patch index of each token row. */
  tokens: number[];
  /** Normalised pixels of each kept patch: [T, 3·P·P], channel-major. */
  pixels: Mat;
  patchEmbed: Mat;
  pos: Mat;
  input: Mat;
  layers: LayerTrace[];
  out: Mat;
}

export interface PredictorTrace {
  contextTokens: number[];
  targetTokens: number[];
  /** Patch index of each row of the joined sequence: context first, then the target block. */
  tokens: number[];
  embedded: Mat;
  contextPos: Mat;
  contextIn: Mat;
  maskRepeated: Mat;
  targetPos: Mat;
  maskIn: Mat;
  input: Mat;
  layers: LayerTrace[];
  normed: Mat;
  maskOut: Mat;
  predicted: Mat;
}

export interface BlockResult {
  predictor: PredictorTrace;
  /** Target-encoder embeddings of this block's patches: [Nt, enc_dim]. */
  target: Mat;
  /** Smooth-L1 per cell, the quantity training averages: [Nt, enc_dim]. */
  error: Mat;
  loss: number;
  /** Cosine similarity of prediction and target, per target patch. */
  cosine: number[];
}

export interface JepaTrace {
  masks: Masks;
  context: EncoderTrace;
  target: EncoderTrace;
  /** Target-encoder output after the unlearned layer norm: [N, enc_dim]. */
  targetNormed: Mat;
  blocks: BlockResult[];
  loss: number;
}

/** CHW float image, normalised with the training mean and std, from HWC bytes. */
export function normalizeImage(model: Model, rgb: Uint8Array): Float32Array {
  const s = model.config.image_size;
  const out = new Float32Array(3 * s * s);
  const { image_mean: mean, image_std: std } = model.manifest;
  for (let i = 0; i < s * s; i++) for (let c = 0; c < 3; c++) out[c * s * s + i] = (rgb[i * 3 + c] / 255 - mean[c]) / std[c];
  return out;
}

/** Flatten the listed patches to rows of [3·P·P], in the order the patch-embedding weights expect. */
export function patchify(model: Model, image: Float32Array, tokens: readonly number[]): Mat {
  const { image_size: s, patch_size: p } = model.config;
  const out = mat(tokens.length, model.patchDim);
  tokens.forEach((patch, t) => {
    const py = Math.floor(patch / model.grid) * p;
    const px = (patch % model.grid) * p;
    let o = t * model.patchDim;
    for (let c = 0; c < 3; c++) for (let y = 0; y < p; y++) for (let x = 0; x < p; x++) out.data[o++] = image[c * s * s + (py + y) * s + px + x];
  });
  return out;
}

export function runLayer(x: Mat, w: LayerWeights, heads: number, eps: number): LayerTrace {
  const T = x.rows;
  const dim = x.cols;
  const A = dim / heads;
  const ln1 = layerNorm(x, eps, w.ln1g, w.ln1b);
  const q = linear(ln1, w.wq, w.bq);
  const k = linear(ln1, w.wk, w.bk);
  const v = linear(ln1, w.wv, w.bv);
  const attn: Mat[] = [];
  const mixed = mat(T, dim);
  const scale = 1 / Math.sqrt(A);
  for (let h = 0; h < heads; h++) {
    const a = mat(T, T);
    for (let i = 0; i < T; i++) {
      let max = -Infinity;
      for (let j = 0; j < T; j++) {
        let s = 0;
        for (let c = 0; c < A; c++) s += q.data[i * dim + h * A + c] * k.data[j * dim + h * A + c];
        s *= scale;
        a.data[i * T + j] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let j = 0; j < T; j++) sum += a.data[i * T + j] = Math.exp(a.data[i * T + j] - max);
      for (let j = 0; j < T; j++) {
        const p = (a.data[i * T + j] /= sum);
        for (let c = 0; c < A; c++) mixed.data[i * dim + h * A + c] += p * v.data[j * dim + h * A + c];
      }
    }
    attn.push(a);
  }
  const attnOut = linear(mixed, w.projW, w.projB);
  const res1 = add(x, attnOut);
  const ln2 = layerNorm(res1, eps, w.ln2g, w.ln2b);
  const fc1 = linear(ln2, w.fc1W, w.fc1B);
  const act = gelu(fc1);
  const mlpOut = linear(act, w.fc2W, w.fc2B);
  const res2 = add(res1, mlpOut);
  return { ln1, q, k, v, attn, mixed, attnOut, res1, ln2, fc1, act, mlpOut, res2 };
}

export function runEncoder(model: Model, w: EncoderWeights, image: Float32Array, tokens: readonly number[]): EncoderTrace {
  const eps = model.manifest.ln_eps;
  const pixels = patchify(model, image, tokens);
  const patchEmbed = linear(pixels, w.patchW, w.patchB);
  const pos = takeRows(w.pos, tokens);
  const input = add(patchEmbed, pos);
  const layers: LayerTrace[] = [];
  let x = input;
  for (const lw of w.layers) {
    const t = runLayer(x, lw, model.config.enc_heads, eps);
    layers.push(t);
    x = t.res2;
  }
  return { tokens: [...tokens], pixels, patchEmbed, pos, input, layers, out: layerNorm(x, eps, w.normG, w.normB) };
}

export function runPredictor(model: Model, contextOut: Mat, contextTokens: readonly number[], targetTokens: readonly number[]): PredictorTrace {
  const w = model.predictor;
  const eps = model.manifest.ln_eps;
  const dim = model.config.pred_dim;
  const embedded = linear(contextOut, w.embedW, w.embedB);
  const contextPos = takeRows(w.pos, contextTokens);
  const contextIn = add(embedded, contextPos);
  const maskRepeated = mat(targetTokens.length, dim);
  for (let t = 0; t < targetTokens.length; t++) maskRepeated.data.set(w.maskToken, t * dim);
  const targetPos = takeRows(w.pos, targetTokens);
  const maskIn = add(maskRepeated, targetPos);
  const input = concatRows(contextIn, maskIn);
  const layers: LayerTrace[] = [];
  let x = input;
  for (const lw of w.layers) {
    const t = runLayer(x, lw, model.config.pred_heads, eps);
    layers.push(t);
    x = t.res2;
  }
  const normed = layerNorm(x, eps, w.normG, w.normB);
  const maskOut = takeRows(
    normed,
    targetTokens.map((_, i) => contextTokens.length + i),
  );
  return {
    contextTokens: [...contextTokens],
    targetTokens: [...targetTokens],
    tokens: [...contextTokens, ...targetTokens],
    embedded,
    contextPos,
    contextIn,
    maskRepeated,
    targetPos,
    maskIn,
    input,
    layers,
    normed,
    maskOut,
    predicted: linear(maskOut, w.projW, w.projB),
  };
}

function smoothL1(pred: Mat, target: Mat): Mat {
  const out = mat(pred.rows, pred.cols);
  for (let i = 0; i < out.data.length; i++) {
    const d = Math.abs(pred.data[i] - target.data[i]);
    out.data[i] = d < 1 ? 0.5 * d * d : d - 0.5;
  }
  return out;
}

const mean = (a: Float32Array) => a.reduce((s, v) => s + v, 0) / a.length;

/** One full JEPA step on one image: both encoders, then the predictor once per target block. */
export function runJepa(model: Model, rgb: Uint8Array, masks: Masks): JepaTrace {
  const image = normalizeImage(model, rgb);
  const all = Array.from({ length: model.numPatches }, (_, i) => i);
  const context = runEncoder(model, model.context, image, masks.context);
  const target = runEncoder(model, model.target, image, all);
  const targetNormed = layerNorm(target.out, model.manifest.ln_eps);
  const blocks = masks.targets.map((tokens): BlockResult => {
    const predictor = runPredictor(model, context.out, masks.context, tokens);
    const tgt = takeRows(targetNormed, tokens);
    const error = smoothL1(predictor.predicted, tgt);
    return {
      predictor,
      target: tgt,
      error,
      loss: mean(error.data),
      cosine: tokens.map((_, i) => cosine(row(predictor.predicted, i), row(tgt, i))),
    };
  });
  return { masks, context, target, targetNormed, blocks, loss: blocks.reduce((s, b) => s + b.loss, 0) / Math.max(1, blocks.length) };
}

/** Channels [h·A, (h+1)·A) of a [T, dim] tensor whose channels are grouped by head. */
export function headSlice(x: Mat, head: number, heads: number): Mat {
  const A = x.cols / heads;
  return sliceCols(x, head * A, A);
}
