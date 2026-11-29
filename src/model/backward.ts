/**
 * The backward pass: how the loss would change if each number changed.
 *
 * Mirrors `runJepa` step for step, in reverse. Gradients for weights are added into `into`, a second
 * model-shaped view over a zeroed float array (see `parseModel`). Gradients for activations are returned
 * as a trace-shaped structure so the scene can draw them in place of the values.
 *
 * `tests/parity.test.ts` checks the weight gradients against PyTorch's autograd.
 */
import type { EncoderTrace, JepaTrace, LayerTrace, PredictorTrace } from "./jepa";
import { add, erf, mat, type Mat } from "./mat";
import type { LayerWeights, Model } from "./weights";

/** d loss / d each activation of one transformer layer. Same field names as `LayerTrace`. */
export interface LayerGrad {
  ln1: Mat;
  q: Mat;
  k: Mat;
  v: Mat;
  /** With respect to the attention weights after softmax, one [T, T] per head. */
  attn: Mat[];
  mixed: Mat;
  attnOut: Mat;
  res1: Mat;
  ln2: Mat;
  fc1: Mat;
  act: Mat;
  mlpOut: Mat;
  res2: Mat;
}

export interface EncoderGrad {
  /** d loss / d normalised pixel, for the context patches: which pixels the loss is sensitive to. */
  pixels: Mat;
  patchEmbed: Mat;
  input: Mat;
  layers: LayerGrad[];
  out: Mat;
}

export interface PredictorGrad {
  embedded: Mat;
  /** With respect to each copy of the mask token. Their sum is the mask token's gradient. */
  maskRepeated: Mat;
  input: Mat;
  layers: LayerGrad[];
  normed: Mat;
  predicted: Mat;
}

export interface JepaGrads {
  context: EncoderGrad;
  /** One per target block, in the order of `trace.blocks`. */
  blocks: PredictorGrad[];
}

/** Backward of y = x Wᵀ + b. Adds to gW and gB, returns d loss / d x. */
function linearBackward(x: Mat, w: Mat, dY: Mat, gW: Mat, gB: Float32Array): Mat {
  const dX = mat(x.rows, x.cols);
  const n = x.cols;
  for (let t = 0; t < x.rows; t++) {
    const xo = t * n;
    for (let o = 0; o < w.rows; o++) {
      const d = dY.data[t * w.rows + o];
      if (d === 0) continue;
      const wo = o * n;
      gB[o] += d;
      for (let i = 0; i < n; i++) {
        gW.data[wo + i] += d * x.data[xo + i];
        dX.data[xo + i] += d * w.data[wo + i];
      }
    }
  }
  return dX;
}

/** Backward of layer norm with learned gain and bias. */
function layerNormBackward(x: Mat, gain: Float32Array, eps: number, dY: Mat, gG: Float32Array, gB: Float32Array): Mat {
  const dX = mat(x.rows, x.cols);
  const C = x.cols;
  const n = new Float32Array(C);
  const dn = new Float32Array(C);
  for (let t = 0; t < x.rows; t++) {
    const o = t * C;
    let mean = 0;
    for (let i = 0; i < C; i++) mean += x.data[o + i];
    mean /= C;
    let v = 0;
    for (let i = 0; i < C; i++) v += (x.data[o + i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / C + eps);
    let mDn = 0;
    let mDnN = 0;
    for (let i = 0; i < C; i++) {
      n[i] = (x.data[o + i] - mean) * inv;
      const d = dY.data[o + i];
      gG[i] += d * n[i];
      gB[i] += d;
      dn[i] = d * gain[i];
      mDn += dn[i];
      mDnN += dn[i] * n[i];
    }
    mDn /= C;
    mDnN /= C;
    for (let i = 0; i < C; i++) dX.data[o + i] = inv * (dn[i] - mDn - n[i] * mDnN);
  }
  return dX;
}

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

function geluBackward(x: Mat, dY: Mat): Mat {
  const dX = mat(x.rows, x.cols);
  for (let i = 0; i < dX.data.length; i++) {
    const v = x.data[i];
    dX.data[i] = dY.data[i] * (0.5 * (1 + erf(v * Math.SQRT1_2)) + v * INV_SQRT_2PI * Math.exp(-0.5 * v * v));
  }
  return dX;
}

/** Backward of multi-head attention, from d loss / d mixed to q, k, v and the attention weights. */
function attentionBackward(t: LayerTrace, dMixed: Mat, heads: number): { dQ: Mat; dK: Mat; dV: Mat; dAttn: Mat[] } {
  const T = t.q.rows;
  const dim = t.q.cols;
  const A = dim / heads;
  const scale = 1 / Math.sqrt(A);
  const dQ = mat(T, dim);
  const dK = mat(T, dim);
  const dV = mat(T, dim);
  const dAttn: Mat[] = [];
  const dA = new Float32Array(T);
  for (let h = 0; h < heads; h++) {
    const a = t.attn[h];
    const g = mat(T, T);
    const off = h * A;
    for (let i = 0; i < T; i++) {
      // mixed_i = Σ_j a_ij v_j
      let dot = 0;
      for (let j = 0; j < T; j++) {
        let s = 0;
        const p = a.data[i * T + j];
        for (let c = 0; c < A; c++) {
          const dm = dMixed.data[i * dim + off + c];
          s += dm * t.v.data[j * dim + off + c];
          dV.data[j * dim + off + c] += p * dm;
        }
        dA[j] = s;
        g.data[i * T + j] = s;
        dot += p * s;
      }
      // softmax over j, then score_ij = scale · q_i · k_j
      for (let j = 0; j < T; j++) {
        const dS = a.data[i * T + j] * (dA[j] - dot) * scale;
        if (dS === 0) continue;
        for (let c = 0; c < A; c++) {
          dQ.data[i * dim + off + c] += dS * t.k.data[j * dim + off + c];
          dK.data[j * dim + off + c] += dS * t.q.data[i * dim + off + c];
        }
      }
    }
    dAttn.push(g);
  }
  return { dQ, dK, dV, dAttn };
}

function layerBackward(x: Mat, t: LayerTrace, w: LayerWeights, g: LayerWeights, heads: number, eps: number, dOut: Mat): { dX: Mat; grad: LayerGrad } {
  // res2 = res1 + mlpOut
  const dAct = linearBackward(t.act, w.fc2W, dOut, g.fc2W, g.fc2B);
  const dFc1 = geluBackward(t.fc1, dAct);
  const dLn2 = linearBackward(t.ln2, w.fc1W, dFc1, g.fc1W, g.fc1B);
  const dRes1 = add(dOut, layerNormBackward(t.res1, w.ln2g, eps, dLn2, g.ln2g, g.ln2b));
  // res1 = x + attnOut
  const dMixed = linearBackward(t.mixed, w.projW, dRes1, g.projW, g.projB);
  const { dQ, dK, dV, dAttn } = attentionBackward(t, dMixed, heads);
  const dLn1 = add(add(linearBackward(t.ln1, w.wq, dQ, g.wq, g.bq), linearBackward(t.ln1, w.wk, dK, g.wk, g.bk)), linearBackward(t.ln1, w.wv, dV, g.wv, g.bv));
  const dX = add(dRes1, layerNormBackward(x, w.ln1g, eps, dLn1, g.ln1g, g.ln1b));
  return {
    dX,
    grad: { ln1: dLn1, q: dQ, k: dK, v: dV, attn: dAttn, mixed: dMixed, attnOut: dRes1, res1: dRes1, ln2: dLn2, fc1: dFc1, act: dAct, mlpOut: dOut, res2: dOut },
  };
}

/** Back through a stack of layers. `input` is what the first layer read. */
function stackBackward(input: Mat, layers: LayerTrace[], w: LayerWeights[], g: LayerWeights[], heads: number, eps: number, dOut: Mat): { dX: Mat; grads: LayerGrad[] } {
  const grads: LayerGrad[] = new Array(layers.length);
  let d = dOut;
  for (let l = layers.length - 1; l >= 0; l--) {
    const r = layerBackward(l === 0 ? input : layers[l - 1].res2, layers[l], w[l], g[l], heads, eps, d);
    grads[l] = r.grad;
    d = r.dX;
  }
  return { dX: d, grads };
}

const lastOf = (input: Mat, layers: LayerTrace[]) => (layers.length ? layers[layers.length - 1].res2 : input);

function predictorBackward(model: Model, into: Model, p: PredictorTrace, contextOut: Mat, dPredicted: Mat): { grad: PredictorGrad; dContextOut: Mat } {
  const w = model.predictor;
  const g = into.predictor;
  const eps = model.manifest.ln_eps;
  const dim = model.config.pred_dim;
  const nc = p.contextTokens.length;
  const nt = p.targetTokens.length;

  const dMaskOut = linearBackward(p.maskOut, w.projW, dPredicted, g.projW, g.projB);
  // only the mask-token rows were kept after the final norm
  const dNormed = mat(nc + nt, dim);
  dNormed.data.set(dMaskOut.data, nc * dim);
  const dLast = layerNormBackward(lastOf(p.input, p.layers), w.normG, eps, dNormed, g.normG, g.normB);
  const { dX: dInput, grads } = stackBackward(p.input, p.layers, w.layers, g.layers, model.config.pred_heads, eps, dLast);

  // input = [embed(context) + pos ; mask token + pos]
  const dEmbedded = mat(nc, dim, dInput.data.slice(0, nc * dim));
  const dMask = mat(nt, dim, dInput.data.slice(nc * dim));
  for (let t = 0; t < nt; t++) for (let c = 0; c < dim; c++) g.maskToken[c] += dMask.data[t * dim + c];
  const dContextOut = linearBackward(contextOut, w.embedW, dEmbedded, g.embedW, g.embedB);
  return { grad: { embedded: dEmbedded, maskRepeated: dMask, input: dInput, layers: grads, normed: dNormed, predicted: dPredicted }, dContextOut };
}

function encoderBackward(model: Model, into: Model, e: EncoderTrace, dOut: Mat): EncoderGrad {
  const w = model.context;
  const g = into.context;
  const eps = model.manifest.ln_eps;
  const dLast = layerNormBackward(lastOf(e.input, e.layers), w.normG, eps, dOut, g.normG, g.normB);
  const { dX: dInput, grads } = stackBackward(e.input, e.layers, w.layers, g.layers, model.config.enc_heads, eps, dLast);
  // input = patch embedding + fixed position embedding
  const dPixels = linearBackward(e.pixels, w.patchW, dInput, g.patchW, g.patchB);
  return { pixels: dPixels, patchEmbed: dInput, input: dInput, layers: grads, out: dOut };
}

/**
 * Gradients of `trace.loss`. Weight gradients are ADDED into `into`; zero its array first.
 * Nothing flows into the target encoder: its output is treated as a constant.
 */
export function backward(model: Model, into: Model, trace: JepaTrace): JepaGrads {
  const M = trace.blocks.length;
  let dContextOut = mat(trace.context.out.rows, trace.context.out.cols);
  const blocks = trace.blocks.map((b) => {
    const pred = b.predictor.predicted;
    // loss = mean over blocks of mean over cells of smooth-L1(pred - target)
    const n = pred.data.length * M;
    const dPred = mat(pred.rows, pred.cols);
    for (let i = 0; i < dPred.data.length; i++) dPred.data[i] = Math.max(-1, Math.min(1, pred.data[i] - b.target.data[i])) / n;
    const r = predictorBackward(model, into, b.predictor, trace.context.out, dPred);
    dContextOut = add(dContextOut, r.dContextOut);
    return r.grad;
  });
  return { context: encoderBackward(model, into, trace.context, dContextOut), blocks };
}
