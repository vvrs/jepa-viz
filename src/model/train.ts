/**
 * Training steps in the browser, so the training view can show weights actually moving.
 *
 * One step is what `training/train.py` does: forward, backward, an AdamW update of the context encoder
 * and predictor, then the target encoder's moving average. It differs from real training in scale only:
 * a batch of one image, a fixed learning rate, and a faster moving average so the target visibly follows.
 */
import { backward, type JepaGrads } from "./backward";
import { runJepa, type JepaTrace, type Masks } from "./jepa";
import { parseModel, trainables, type Model, type Trainable } from "./weights";

export const LEARNING_RATE = 5e-4;
export const WEIGHT_DECAY = 0.05;
/** Share of its old value the target encoder keeps each step. Training ran from 0.99 up to 1. */
export const EMA = 0.99;
const BETA1 = 0.9;
const BETA2 = 0.999;

export interface Analysis {
  trace: JepaTrace;
  grads: JepaGrads;
}

export class Trainer {
  /** d loss / d weight for the last analysed input, addressed like the model. */
  readonly grads: Model;
  /** Losses of the steps taken, oldest first. */
  readonly history: number[] = [];
  private readonly shipped: Float32Array;
  private readonly params: Trainable[];
  private readonly m: Float32Array;
  private readonly v: Float32Array;

  constructor(readonly model: Model) {
    this.shipped = model.data.slice();
    this.grads = parseModel(model.manifest, new Float32Array(model.data.length));
    this.params = trainables(model.manifest);
    this.m = new Float32Array(model.data.length);
    this.v = new Float32Array(model.data.length);
  }

  get steps(): number {
    return this.history.length;
  }

  /** Forward and backward on the current weights. Changes nothing but `grads`. */
  analyse(rgb: Uint8Array, masks: Masks): Analysis {
    const trace = runJepa(this.model, rgb, masks);
    this.grads.data.fill(0);
    return { trace, grads: backward(this.model, this.grads, trace) };
  }

  /** One training step on one image. Returns the loss before the update. */
  step(rgb: Uint8Array, masks: Masks): number {
    const { trace } = this.analyse(rgb, masks);
    const w = this.model.data;
    const g = this.grads.data;
    const t = this.steps + 1;
    const c1 = 1 - Math.pow(BETA1, t);
    const c2 = 1 - Math.pow(BETA2, t);
    for (const p of this.params) {
      for (let i = p.offset; i < p.offset + p.size; i++) {
        this.m[i] = BETA1 * this.m[i] + (1 - BETA1) * g[i];
        this.v[i] = BETA2 * this.v[i] + (1 - BETA2) * g[i] * g[i];
        if (p.decay) w[i] -= LEARNING_RATE * WEIGHT_DECAY * w[i];
        w[i] -= (LEARNING_RATE * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + 1e-8);
      }
      // the target encoder takes no gradient: it drifts toward the context encoder
      if (p.targetOffset !== undefined) {
        for (let i = 0; i < p.size; i++) w[p.targetOffset + i] = EMA * w[p.targetOffset + i] + (1 - EMA) * w[p.offset + i];
      }
    }
    this.history.push(trace.loss);
    return trace.loss;
  }

  /** Back to the weights that shipped. */
  reset(): void {
    this.model.data.set(this.shipped);
    this.m.fill(0);
    this.v.fill(0);
    this.history.length = 0;
  }

  /**
   * How the target encoder's movement since the shipped weights compares with the context encoder's:
   * its size as a share of the context encoder's, and the cosine between the two. Null before any step.
   */
  drift(): { ratio: number; alignment: number } | null {
    if (this.steps === 0) return null;
    const w = this.model.data;
    let cc = 0;
    let tt = 0;
    let ct = 0;
    for (const p of this.params) {
      if (p.targetOffset === undefined) continue;
      for (let i = 0; i < p.size; i++) {
        const dc = w[p.offset + i] - this.shipped[p.offset + i];
        const dt = w[p.targetOffset + i] - this.shipped[p.targetOffset + i];
        cc += dc * dc;
        tt += dt * dt;
        ct += dc * dt;
      }
    }
    return { ratio: Math.sqrt(tt / cc), alignment: ct / Math.sqrt(cc * tt) };
  }

  /** Current weights minus the shipped ones, addressed like the model. */
  delta(): Model {
    const d = new Float32Array(this.model.data.length);
    for (let i = 0; i < d.length; i++) d[i] = this.model.data[i] - this.shipped[i];
    return parseModel(this.model.manifest, d);
  }
}
