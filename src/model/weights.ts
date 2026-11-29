import { mat, type Mat } from "./mat";

export interface ModelConfig {
  image_size: number;
  patch_size: number;
  enc_dim: number;
  enc_depth: number;
  enc_heads: number;
  pred_dim: number;
  pred_depth: number;
  pred_heads: number;
  mlp_ratio: number;
}

/** The manifest `training/export.py` writes next to the float32 blob. */
export interface Manifest {
  config: ModelConfig;
  image_mean: [number, number, number];
  image_std: [number, number, number];
  ln_eps: number;
  /** Names of the classes the linear probe chooses between, in output order. */
  classes: string[];
  metrics: Record<string, number>;
  training: Record<string, string | number>;
  tensors: Record<string, { shape: number[]; offset: number }>;
}

export interface LayerWeights {
  ln1g: Float32Array;
  ln1b: Float32Array;
  /** q, k and v projections, each [dim, dim] with rows grouped by head. */
  wq: Mat;
  wk: Mat;
  wv: Mat;
  bq: Float32Array;
  bk: Float32Array;
  bv: Float32Array;
  projW: Mat;
  projB: Float32Array;
  ln2g: Float32Array;
  ln2b: Float32Array;
  fc1W: Mat;
  fc1B: Float32Array;
  fc2W: Mat;
  fc2B: Float32Array;
}

export interface EncoderWeights {
  patchW: Mat;
  patchB: Float32Array;
  pos: Mat;
  layers: LayerWeights[];
  normG: Float32Array;
  normB: Float32Array;
}

export interface PredictorWeights {
  embedW: Mat;
  embedB: Float32Array;
  maskToken: Float32Array;
  pos: Mat;
  layers: LayerWeights[];
  normG: Float32Array;
  normB: Float32Array;
  projW: Mat;
  projB: Float32Array;
}

/** The linear classifier fitted on the frozen target encoder's pooled output. */
export interface ProbeWeights {
  w: Mat;
  b: Float32Array;
}

export interface Model {
  config: ModelConfig;
  manifest: Manifest;
  /** Every tensor, back to back. All the fields below are views into it, so writing here changes the model. */
  data: Float32Array;
  grid: number;
  numPatches: number;
  patchDim: number;
  context: EncoderWeights;
  target: EncoderWeights;
  predictor: PredictorWeights;
  probe: ProbeWeights;
}

/**
 * Views over a float array laid out as the manifest says. Pass the weights to get the model, or any
 * array of the same length (gradients, a difference of two weight sets) to address it tensor by tensor.
 */
export function parseModel(manifest: Manifest, blob: ArrayBuffer | Float32Array): Model {
  const all = blob instanceof Float32Array ? blob : new Float32Array(blob);
  const vec = (name: string): Float32Array => {
    const t = manifest.tensors[name];
    if (!t) throw new Error(`weights are missing tensor "${name}"`);
    return all.subarray(t.offset, t.offset + t.shape.reduce((a, b) => a * b, 1));
  };
  const m2 = (name: string): Mat => {
    const [rows, cols] = manifest.tensors[name].shape;
    return mat(rows, cols, vec(name));
  };
  const layer = (p: string, dim: number): LayerWeights => {
    const qkv = vec(`${p}.qkv.w`);
    const qkvB = vec(`${p}.qkv.b`);
    const part = (i: number) => mat(dim, dim, qkv.subarray(i * dim * dim, (i + 1) * dim * dim));
    const partB = (i: number) => qkvB.subarray(i * dim, (i + 1) * dim);
    return {
      ln1g: vec(`${p}.ln1.g`),
      ln1b: vec(`${p}.ln1.b`),
      wq: part(0),
      wk: part(1),
      wv: part(2),
      bq: partB(0),
      bk: partB(1),
      bv: partB(2),
      projW: m2(`${p}.proj.w`),
      projB: vec(`${p}.proj.b`),
      ln2g: vec(`${p}.ln2.g`),
      ln2b: vec(`${p}.ln2.b`),
      fc1W: m2(`${p}.fc1.w`),
      fc1B: vec(`${p}.fc1.b`),
      fc2W: m2(`${p}.fc2.w`),
      fc2B: vec(`${p}.fc2.b`),
    };
  };
  const cfg = manifest.config;
  const layers = (p: string, depth: number, dim: number) => Array.from({ length: depth }, (_, i) => layer(`${p}.L${i}`, dim));
  const encoder = (p: string): EncoderWeights => ({
    patchW: m2(`${p}.patch.w`),
    patchB: vec(`${p}.patch.b`),
    pos: m2(`${p}.pos`),
    layers: layers(p, cfg.enc_depth, cfg.enc_dim),
    normG: vec(`${p}.norm.g`),
    normB: vec(`${p}.norm.b`),
  });
  const grid = cfg.image_size / cfg.patch_size;
  return {
    config: cfg,
    manifest,
    data: all,
    grid,
    numPatches: grid * grid,
    patchDim: 3 * cfg.patch_size * cfg.patch_size,
    context: encoder("context"),
    target: encoder("target"),
    predictor: {
      embedW: m2("predictor.embed.w"),
      embedB: vec("predictor.embed.b"),
      maskToken: vec("predictor.mask_token"),
      pos: m2("predictor.pos"),
      layers: layers("predictor", cfg.pred_depth, cfg.pred_dim),
      normG: vec("predictor.norm.g"),
      normB: vec("predictor.norm.b"),
      projW: m2("predictor.proj.w"),
      projB: vec("predictor.proj.b"),
    },
    probe: { w: m2("probe.w"), b: vec("probe.b") },
  };
}

/** One tensor that gradient descent updates, located in the model's float array. */
export interface Trainable {
  name: string;
  offset: number;
  size: number;
  /** Weight decay applies to matrices and the mask token, not to biases or layer-norm parameters. */
  decay: boolean;
  /** For context-encoder tensors: where the target encoder's copy sits, for the moving average. */
  targetOffset?: number;
}

/** The context encoder's and predictor's learned tensors. Position embeddings are fixed and the target encoder only follows. */
export function trainables(manifest: Manifest): Trainable[] {
  return Object.entries(manifest.tensors)
    .filter(([name]) => (name.startsWith("context.") || name.startsWith("predictor.")) && !name.endsWith(".pos"))
    .map(([name, t]) => ({
      name,
      offset: t.offset,
      size: t.shape.reduce((a, b) => a * b, 1),
      decay: t.shape.length > 1 || name === "predictor.mask_token",
      targetOffset: name.startsWith("context.") ? manifest.tensors[name.replace("context.", "target.")].offset : undefined,
    }));
}

export async function loadModel(base: string): Promise<Model> {
  const [manifest, blob] = await Promise.all([
    fetch(`${base}/nano-ijepa.json`).then((r) => r.json() as Promise<Manifest>),
    fetch(`${base}/nano-ijepa.bin`).then((r) => r.arrayBuffer()),
  ]);
  return parseModel(manifest, blob);
}
