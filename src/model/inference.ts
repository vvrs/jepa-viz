/**
 * Inference: what the trained encoder is used for. No masks, no predictor, no loss.
 * The target encoder reads the whole image, its patch embeddings are averaged, and a linear probe
 * fitted on those averages names the class. `training/export.py` fits and ships the probe.
 */
import { runEncoder, normalizeImage, type EncoderTrace } from "./jepa";
import { linear, mat, type Mat } from "./mat";
import type { Model } from "./weights";

export interface InferenceTrace {
  encoder: EncoderTrace;
  /** Mean of the encoder's output over all patches: [1, enc_dim]. */
  pooled: Mat;
  /** One score per class: [1, classes]. */
  logits: Mat;
  /** Softmax of the logits. */
  probs: Float32Array;
  /** Index of the most probable class. */
  top: number;
}

export function runInference(model: Model, rgb: Uint8Array): InferenceTrace {
  const all = Array.from({ length: model.numPatches }, (_, i) => i);
  const encoder = runEncoder(model, model.target, normalizeImage(model, rgb), all);
  const C = encoder.out.cols;
  const pooled = mat(1, C);
  for (let t = 0; t < encoder.out.rows; t++) for (let c = 0; c < C; c++) pooled.data[c] += encoder.out.data[t * C + c] / encoder.out.rows;
  const logits = linear(pooled, model.probe.w, model.probe.b);
  const max = logits.data.reduce((a, b) => Math.max(a, b), -Infinity);
  const exp = logits.data.map((v) => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  const probs = exp.map((v) => v / sum);
  return { encoder, pooled, logits, probs, top: probs.indexOf(probs.reduce((a, b) => Math.max(a, b), 0)) };
}
