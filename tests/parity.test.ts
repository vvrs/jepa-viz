import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { runJepa } from "../src/model/jepa";
import { sampleMasks, unusedPatches } from "../src/model/masking";
import { runInference } from "../src/model/inference";
import { Trainer } from "../src/model/train";
import { parseModel, trainables, type Manifest, type Model } from "../src/model/weights";
import { buildLayout } from "../src/scene/layout";
import { weightOf, withDeltas, withGradients } from "../src/scene/overlay";

const here = (p: string) => new URL(p, import.meta.url);
const manifest = JSON.parse(readFileSync(here("../public/model/nano-ijepa.json"), "utf8")) as Manifest;
const bin = readFileSync(here("../public/model/nano-ijepa.bin"));
const model = parseModel(manifest, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const samples = readFileSync(here("../public/model/samples.bin"));
const ref = JSON.parse(readFileSync(here("./fixtures/reference.json"), "utf8"));

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

describe("browser forward pass matches PyTorch", () => {
  const n = model.config.image_size ** 2 * 3;
  const rgb = new Uint8Array(samples.subarray(ref.sample * n, (ref.sample + 1) * n));
  const trace = runJepa(model, rgb, { context: ref.context, targets: ref.targets });

  it("context encoder output", () => expect(maxDiff(trace.context.out.data, ref.context_out)).toBeLessThan(2e-4));
  it("target embeddings", () => expect(maxDiff(trace.targetNormed.data, ref.target_normed)).toBeLessThan(2e-4));
  it("predictions for every target block", () => {
    trace.blocks.forEach((b, i) => expect(maxDiff(b.predictor.predicted.data, ref.predicted[i])).toBeLessThan(2e-4));
  });
  it("loss", () => expect(Math.abs(trace.loss - ref.loss)).toBeLessThan(1e-5));
  it("attention rows sum to one", () => {
    const a = trace.context.layers[0].attn[0];
    for (let i = 0; i < a.rows; i++) {
      let s = 0;
      for (let j = 0; j < a.cols; j++) s += a.data[i * a.cols + j];
      expect(s).toBeCloseTo(1, 5);
    }
  });
});

describe("mask sampler", () => {
  it("keeps context and targets disjoint, and is repeatable", () => {
    for (let seed = 0; seed < 200; seed++) {
      const m = sampleMasks(seed, model.grid);
      expect(m.targets).toHaveLength(4);
      expect(m.context.length).toBeGreaterThanOrEqual(10);
      const targets = new Set(m.targets.flat());
      expect(m.context.some((p) => targets.has(p))).toBe(false);
      expect(new Set(m.targets.map((t) => t.length)).size).toBe(1);
      expect(m.context.length + targets.size + unusedPatches(m, model.numPatches).length).toBe(model.numPatches);
      expect(sampleMasks(seed, model.grid)).toEqual(m);
    }
  });
});

describe("backward pass matches PyTorch autograd", () => {
  const n = model.config.image_size ** 2 * 3;
  const rgb = new Uint8Array(samples.subarray(ref.sample * n, (ref.sample + 1) * n));
  const masks = { context: ref.context, targets: ref.targets };

  it("gradient norm of every trainable tensor", () => {
    const trainer = new Trainer(parseModel(manifest, model.data.slice()));
    trainer.analyse(rgb, masks);
    const params = trainables(manifest);
    expect(params.map((p) => p.name).sort()).toEqual(Object.keys(ref.grad_norms).sort());
    for (const p of params) {
      const g = trainer.grads.data.subarray(p.offset, p.offset + p.size);
      const norm = Math.sqrt(g.reduce((s, v) => s + v * v, 0));
      const want = ref.grad_norms[p.name] as number;
      expect(Math.abs(norm - want), p.name).toBeLessThan(1e-6 + 2e-3 * want);
    }
  });

  it("gradient values of the small tensors", () => {
    const trainer = new Trainer(parseModel(manifest, model.data.slice()));
    trainer.analyse(rgb, masks);
    const byName = new Map(trainables(manifest).map((p) => [p.name, p]));
    for (const [name, want] of Object.entries(ref.grads as Record<string, number[]>)) {
      const p = byName.get(name)!;
      const scale = Math.max(...want.map(Math.abs));
      expect(maxDiff(trainer.grads.data.subarray(p.offset, p.offset + p.size), want), name).toBeLessThan(1e-7 + 2e-3 * scale);
    }
  });
});

describe("training in the browser", () => {
  const n = model.config.image_size ** 2 * 3;
  const rgb = new Uint8Array(samples.subarray(0, n));
  const masks = sampleMasks(4, model.grid);

  it("lowers the loss on the image it trains on, moves the target encoder, and resets", () => {
    const live = parseModel(manifest, model.data.slice());
    const trainer = new Trainer(live);
    const targetBefore = live.target.patchW.data.slice();
    const first = trainer.step(rgb, masks);
    for (let i = 0; i < 14; i++) trainer.step(rgb, masks);
    const last = trainer.analyse(rgb, masks).trace.loss;
    expect(last).toBeLessThan(first * 0.9);
    expect(maxDiff(live.target.patchW.data, targetBefore)).toBeGreaterThan(0);
    expect(maxDiff(live.probe.w.data, model.probe.w.data)).toBe(0);
    expect(trainer.steps).toBe(15);
    trainer.reset();
    expect(maxDiff(live.data, model.data)).toBe(0);
    expect(trainer.steps).toBe(0);
  });
});

describe("inference", () => {
  it("probe logits match PyTorch", () => {
    const n = model.config.image_size ** 2 * 3;
    const out = runInference(model, new Uint8Array(samples.subarray(ref.sample * n, (ref.sample + 1) * n)));
    expect(maxDiff(out.logits.data, ref.probe_logits)).toBeLessThan(5e-4);
    expect(out.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
    expect(manifest.classes).toHaveLength(out.probs.length);
  });
});

describe("overlay", () => {
  const n = model.config.image_size ** 2 * 3;
  const rgb = new Uint8Array(samples.subarray(0, n));
  const masks = sampleMasks(4, model.grid);
  const trainer = new Trainer(parseModel(manifest, model.data.slice()));
  const { trace, grads } = trainer.analyse(rgb, masks);
  const forward = buildLayout(trainer.model, trace, rgb, 0);

  it("finds the same tensor for a weight block as the layout drew", () => {
    const fixed: string[] = [];
    for (const b of forward.blocks.filter((b) => b.role === "weight")) {
      const s = weightOf(trainer.model, b.id);
      if (!s) {
        fixed.push(b.id);
        continue;
      }
      for (const [c, r] of [[0, 0], [b.cols - 1, b.rows - 1], [Math.floor(b.cols / 2), Math.floor(b.rows / 3)]]) {
        const want = s.pair ? s.pair[c][r] : s.m.data[r * s.m.cols + c];
        expect(b.value!(c, r), b.id).toBe(want);
      }
    }
    // only the fixed position embeddings have no learned tensor behind them
    expect(fixed.sort()).toEqual(["ctx.stem.pos", "pred.stem.ctxPos", "pred.stem.tgtPos", "tgt.stem.pos"]);
  });

  it("paints a gradient on every block of the context encoder and predictor, and greys the rest", () => {
    const g = withGradients(forward, grads, trainer.grads, 0);
    expect(g.blocks).toHaveLength(forward.blocks.length);
    for (const b of g.blocks) {
      const learned = (b.id.startsWith("ctx.") || b.id.startsWith("pred.")) && !/[pP]os$/.test(b.id);
      if (b.id.startsWith("loss.")) continue;
      expect(b.inert === undefined, b.id).toBe(learned);
      if (learned) expect(b.unit, b.id).toMatch(/^d loss/);
    }
    expect(g.arrows.length).toBeGreaterThan(40);
    expect(g.arrows.every((a) => !a.from.startsWith("tgt.") && !a.to.startsWith("tgt."))).toBe(true);
  });

  it("shows no weight change before training and some after", () => {
    const changed = (m: Model) => withDeltas(forward, m).blocks.filter((b) => b.unit && b.value!(0, 0) !== 0).length;
    expect(changed(trainer.delta())).toBe(0);
    trainer.step(rgb, masks);
    expect(changed(trainer.delta())).toBeGreaterThan(100);
    expect(trainer.drift()!.ratio).toBeGreaterThan(0);
    trainer.reset();
  });
});
