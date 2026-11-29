/**
 * Repaint a forward layout to show something other than values: the backward pass's gradients, or how far
 * training has moved each weight. Positions and ids stay as they are, so steps and camera framings still apply.
 */
import type { JepaGrads, LayerGrad } from "../model/backward";
import { mat, type Mat } from "../model/mat";
import type { EncoderWeights, LayerWeights, Model, PredictorWeights } from "../model/weights";
import { bake, diverging, greyed, robustScale, type RGB } from "./colors";
import type { BlockSpec, Layout } from "./layout";

/** What the blocks are painted with. */
export type Display = "forward" | "gradient" | "delta";

/** Reveal stages of the gradient display, in the order the gradient travels. */
export const BACK_STAGE = { loss: 0, predictor: 1, context: 2 } as const;

/** A tensor to paint into a block: its numbers, and whether rows are tokens (activations) or outputs (weights). */
interface Source {
  m: Mat;
  tokensAlongRows: boolean;
  /** γ|β blocks hold two vectors side by side, each on its own scale. */
  pair?: [Float32Array, Float32Array];
}

const col = (v: Float32Array): Source => ({ m: mat(v.length, 1, v), tokensAlongRows: false });
const w2 = (m: Mat): Source => ({ m, tokensAlongRows: false });
const act = (m: Mat): Source => ({ m, tokensAlongRows: true });
const pair = (g: Float32Array, b: Float32Array): Source => ({ m: mat(g.length, 1, g), tokensAlongRows: false, pair: [g, b] });

function layerWeight(w: LayerWeights, field: string): Source | null {
  switch (field) {
    case "qW":
      return w2(w.wq);
    case "kW":
      return w2(w.wk);
    case "vW":
      return w2(w.wv);
    case "qB":
      return col(w.bq);
    case "kB":
      return col(w.bk);
    case "vB":
      return col(w.bv);
    case "projW":
      return w2(w.projW);
    case "projB":
      return col(w.projB);
    case "fc1W":
      return w2(w.fc1W);
    case "fc1B":
      return col(w.fc1B);
    case "fc2W":
      return w2(w.fc2W);
    case "fc2B":
      return col(w.fc2B);
    case "ln1p":
      return pair(w.ln1g, w.ln1b);
    case "ln2p":
      return pair(w.ln2g, w.ln2b);
    default:
      return null;
  }
}

const split = (id: string) => {
  const m = /^(ctx|tgt|pred)\.(?:L(\d+)\.)?(.+)$/.exec(id);
  return m ? { net: m[1] as "ctx" | "tgt" | "pred", layer: m[2] === undefined ? -1 : Number(m[2]), field: m[3] } : null;
};

/**
 * The learned tensor a weight block shows, looked up in any model-shaped view: the weights themselves,
 * their gradients, or their change. Null for blocks that hold no learned tensor.
 */
export function weightOf(model: Model, id: string): Source | null {
  const p = split(id);
  if (!p) return null;
  const net: EncoderWeights | PredictorWeights = p.net === "ctx" ? model.context : p.net === "tgt" ? model.target : model.predictor;
  if (p.layer >= 0) return layerWeight(net.layers[p.layer], p.field);
  if (p.field === "normp") return pair(net.normG, net.normB);
  if (p.net === "pred") {
    const w = model.predictor;
    if (p.field === "stem.embedW") return w2(w.embedW);
    if (p.field === "stem.embedB") return col(w.embedB);
    if (p.field === "stem.maskToken") return col(w.maskToken);
    if (p.field === "projW") return w2(w.projW);
    if (p.field === "projB") return col(w.projB);
    return null;
  }
  const e = net as EncoderWeights;
  if (p.field === "stem.patchW") return w2(e.patchW);
  if (p.field === "stem.patchB") return col(e.patchB);
  return null;
}

/** d loss / d activation for an activation block of the context encoder or the predictor. */
function activationGradOf(grads: JepaGrads, selected: number, id: string): Source | null {
  const p = split(id);
  if (!p || p.net === "tgt") return null;
  const pg = grads.blocks[selected];
  if (p.layer >= 0) {
    const lg: LayerGrad = (p.net === "ctx" ? grads.context.layers : pg.layers)[p.layer];
    const head = /^attn\.h(\d+)$/.exec(p.field);
    if (head) return act(lg.attn[Number(head[1])]);
    const m = (lg as unknown as Record<string, Mat | Mat[]>)[p.field];
    return m && !Array.isArray(m) ? act(m) : null;
  }
  if (p.net === "ctx") {
    const g = grads.context;
    const byField: Record<string, Mat> = { "stem.pixels": g.pixels, "stem.embed": g.patchEmbed, "stem.input": g.input, out: g.out };
    return byField[p.field] ? act(byField[p.field]) : null;
  }
  const byField: Record<string, Mat> = { "stem.embedded": pg.embedded, "stem.mask": pg.maskRepeated, "stem.input": pg.input, normed: pg.normed, predicted: pg.predicted };
  return byField[p.field] ? act(byField[p.field]) : null;
}

/** Repaint a block from a source, keeping its place. `scale` overrides the block's own colour scale. */
function repaint(b: BlockSpec, s: Source, over: Partial<BlockSpec>, scale?: number): BlockSpec {
  const { m } = s;
  let paint: (c: number, r: number) => RGB;
  let value: (c: number, r: number) => number;
  if (s.pair) {
    const [g, bias] = s.pair;
    const cg = diverging("gradient", scale ?? robustScale(g));
    const cb = diverging("gradient", scale ?? robustScale(bias));
    paint = (c, r) => (c === 0 ? cg(g[r]) : cb(bias[r]));
    value = (c, r) => (c === 0 ? g[r] : bias[r]);
  } else {
    const color = diverging("gradient", scale ?? robustScale(m.data));
    value = s.tokensAlongRows ? (c, r) => m.data[c * m.cols + r] : (c, r) => m.data[r * m.cols + c];
    paint = (c, r) => color(value(c, r));
  }
  return { ...b, ...over, role: "gradient", tex: bake(b.cols, b.rows, paint), value, describe: undefined };
}

const inert = (b: BlockSpec, why: string): BlockSpec => ({ ...b, tex: greyed(b.tex), inert: why, stage: -1 });

function whyInert(id: string): string {
  if (id.startsWith("tgt.") || id === "img.tgt" || id === "loss.targets") return "No gradient reaches the target encoder. Its output is treated as a fixed answer, not something to adjust.";
  if (id.startsWith("img.")) return "The input image is given, not learned.";
  if (id.endsWith("Pos") || id.endsWith(".pos")) return "Position embeddings are fixed sine and cosine waves. Nothing here is learned, so no gradient is kept.";
  return "Not part of the backward pass.";
}

/**
 * The backward pass. Every block the gradient passes through shows d loss / d cell, and arrows turn round.
 * Blocks it never reaches go grey. Weight gradients are summed over all target blocks, which is what training uses;
 * activation gradients in the predictor are for the selected block.
 */
export function withGradients(layout: Layout, grads: JepaGrads, weightGrads: Model, selected: number): Layout {
  const live = new Set<string>();
  const blocks = layout.blocks.map((b) => {
    const stage = b.id.startsWith("ctx.") ? BACK_STAGE.context : b.id === "pred.predicted" || b.id.startsWith("pred.proj") ? BACK_STAGE.loss : BACK_STAGE.predictor;
    if (b.id === "loss.error" || b.id === "loss.cos") return { ...b, stage: BACK_STAGE.loss };
    const isWeight = b.role === "weight";
    const s = isWeight ? weightOf(weightGrads, b.id) : activationGradOf(grads, selected, b.id);
    if (!s || b.id.startsWith("tgt.")) return inert(b, whyInert(b.id));
    live.add(b.id);
    return repaint(b, s, {
      stage,
      title: `${b.title} · gradient`,
      unit: isWeight ? "d loss / d weight" : "d loss / d cell",
      note: isWeight
        ? "How the loss would change if this weight grew. Training moves each weight a small step the other way. Orange is positive, blue negative."
        : "How the loss would change if this number grew. Orange is positive, blue negative. Each block has its own colour scale.",
    });
  });
  live.add("loss.error");
  // the gradient travels against the data: turn the arrows round, and drop those that touch a block it never reaches
  const arrows = layout.arrows
    .filter((a) => live.has(a.from) && live.has(a.to))
    .map((a) => ({ ...a, role: "gradient" as const, points: [...a.points].reverse(), from: a.to, to: a.from }));
  return { blocks, arrows, headings: layout.headings, reverse: true };
}

/**
 * How far training in the browser has moved each weight from where it started. Activations keep their values.
 * The target encoder's blocks use the colour scale of the context encoder's matching block, so its slower drift
 * reads as a fainter copy.
 */
export function withDeltas(layout: Layout, delta: Model): Layout {
  const scaleOf = (s: Source) => (s.pair ? undefined : robustScale(s.m.data));
  const blocks = layout.blocks.map((b) => {
    if (b.role !== "weight") return b;
    const s = weightOf(delta, b.id);
    if (!s) return b;
    const lead = b.id.startsWith("tgt.") ? weightOf(delta, b.id.replace("tgt.", "ctx.")) : null;
    return repaint(
      b,
      s,
      {
        title: `${b.title} · change`,
        unit: "change since the shipped weights",
        note: b.id.startsWith("tgt.")
          ? "How far this target-encoder weight has drifted toward the context encoder's. Drawn on the context encoder's scale, so it is fainter."
          : "How far training has moved each weight from where it started. Orange went up, blue went down. Dark means untouched.",
      },
      lead ? scaleOf(lead) : undefined,
    );
  });
  return { ...layout, blocks };
}
