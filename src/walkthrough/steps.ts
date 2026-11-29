/** The walkthrough: what each step says, which blocks it lights, and where the camera goes. */
import type { InferenceTrace } from "../model/inference";
import type { JepaTrace } from "../model/jepa";
import { EMA, LEARNING_RATE } from "../model/train";
import type { Model } from "../model/weights";
import { INFER_STAGE, STAGE } from "../scene/layout";
import { BACK_STAGE, type Display } from "../scene/overlay";
import type { Framing } from "../scene/view";

export interface StepContext {
  model: Model;
  trace: JepaTrace;
  /** Index of the target block the predictor is shown working on. */
  block: number;
  inference: InferenceTrace;
  /** The current photo's true class. */
  label: string;
  /** Loss of each training step taken in the browser, oldest first. */
  losses: number[];
  /** Target encoder's movement against the context encoder's since the shipped weights; null before any step. */
  drift: { ratio: number; alignment: number } | null;
}

export interface Step {
  id: string;
  title: string;
  /** HTML. Class names c-context, c-target, c-predictor, c-weight colour a word like its network. */
  body: (c: StepContext) => string;
  stage: number;
  /** Id prefixes kept bright; null leaves everything bright. */
  focus: string[] | null;
  frame: Framing;
  /** What the blocks are painted with. Values, unless the step says otherwise. */
  display?: Display;
}

const ctx = (s: string) => `<b class="c-context">${s}</b>`;
const tgt = (s: string) => `<b class="c-target">${s}</b>`;
const prd = (s: string) => `<b class="c-predictor">${s}</b>`;
const wgt = (s: string) => `<b class="c-weight">${s}</b>`;
const num = (n: number, digits = 2) => n.toFixed(digits);
const pct = (n: number) => `${Math.round(n * 100)}%`;
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);

const L0 = "ctx.L0";

const grad = (s: string) => `<b class="c-gradient">${s}</b>`;
const out = (s: string) => `<b class="c-output">${s}</b>`;

/** One training step: the forward pass, then the backward pass and the two updates. */
export const TRAIN_STEPS: Step[] = [
  {
    id: "intro",
    title: "A JEPA, running",
    stage: STAGE.loss,
    focus: null,
    frame: { ids: ["img", "ctx", "tgt", "pred", "loss"], yaw: -0.8, pitch: 0.3, pad: 1.02 },
    body: ({ model }) => `
      <p>This is a small <b>I-JEPA</b>, an image Joint-Embedding Predictive Architecture, running on one image right now in your browser. Every cell you see is a real number: an activation the model just computed, or one of its ${Math.round(model.manifest.metrics.trainable_parameters / 1000)}k trained weights.</p>
      <p>A JEPA learns by a guessing game. Hide parts of an image, then predict the hidden parts from what is left. The twist is <em>what</em> it predicts. Not pixels: it predicts <b>embeddings</b>, the vectors a second network computes for the hidden parts.</p>
      <p>Three networks play:</p>
      <ul>
        <li>${ctx("Context encoder")}: reads the visible patches.</li>
        <li>${tgt("Target encoder")}: reads the whole image and produces the answers.</li>
        <li>${prd("Predictor")}: guesses those answers from the context alone.</li>
      </ul>
      <p>Press <kbd>→</kbd> to follow one image through all three, then to watch the model learn from the result. The <b>Inference</b> tab above shows what the trained encoder is used for afterwards.</p>`,
  },
  {
    id: "image",
    title: "The image",
    stage: STAGE.image,
    focus: ["img.source"],
    frame: { ids: ["img.source"], pad: 1.7 },
    body: ({ model }) => {
      const s = model.config.image_size;
      const p = model.config.patch_size;
      return `
      <p>The input is ${s}×${s} pixels with three colour values each: ${(s * s * 3).toLocaleString()} numbers.</p>
      <p>A vision transformer does not read pixels one at a time. It cuts the image into a ${model.grid}×${model.grid} grid of ${p}×${p}-pixel <b>patches</b> and treats each patch as one token, the way a language model treats a word.</p>
      <p>That gives ${model.numPatches} tokens. Hover the image: the patch under the cursor lights up, and so does its column in every tensor downstream.</p>
      <p class="aside">Pick another image in the <b>Input</b> card on the right at any time. Everything recomputes.</p>`;
    },
  },
  {
    id: "masks",
    title: "Hide and seek",
    stage: STAGE.masks,
    focus: ["img"],
    frame: { ids: ["img"], pad: 1.3 },
    body: ({ trace, model }) => {
      const nt = trace.masks.targets[0].length;
      return `
      <p>Before anything runs, a sampler decides who sees what.</p>
      <p>First it draws ${trace.masks.targets.length} ${tgt("target blocks")} (warm outlines), each ${nt} patches, about ${pct(nt / model.numPatches)} of the image. These are the regions to be predicted.</p>
      <p>Then it draws one large ${ctx("context block")} and removes every patch that falls inside a target. What survives is the context: ${trace.masks.context.length} patches here. So the context never contains the answer.</p>
      <p>Above the image is what the ${ctx("context encoder")} is given. Below it, the ${tgt("target encoder")} gets the whole image.</p>
      <p class="aside">Press <b>New masks</b> to draw again, or click patches in the Input card to add or remove them from the context.</p>`;
    },
  },
  {
    id: "patches",
    title: "Patches become vectors",
    stage: STAGE.patches,
    focus: ["img.ctx", "ctx.stem.pixels", "ctx.stem.patchW", "ctx.stem.patchB", "ctx.stem.embed"],
    frame: { ids: ["ctx.stem.pixels", "ctx.stem.patchW", "ctx.stem.embed"], pad: 1.2 },
    body: ({ model, trace }) => `
      <p>Each of the ${trace.masks.context.length} visible patches is unrolled into a column of ${model.patchDim} numbers: its ${model.config.patch_size ** 2} red values, then green, then blue. That is the tall block. Hidden patches are simply absent, so the context encoder does less work than the target encoder will.</p>
      <p>Each column is then multiplied by the ${wgt("patch embedding weights")}, a ${model.patchDim}→${model.config.enc_dim} linear map. Every row of that matrix is a small learned filter. Its dot product with a patch gives one of the patch's ${model.config.enc_dim} channels.</p>
      <p>The result is one ${model.config.enc_dim}-number vector per patch: a <b>token</b>.</p>
      <p class="aside">Colour shows sign and size: bright ${ctx("teal")} is strongly positive, <b class="c-neg-context">blue</b> strongly negative, dark is near zero.</p>`,
  },
  {
    id: "position",
    title: "Where each patch came from",
    stage: STAGE.position,
    focus: ["ctx.stem.embed", "ctx.stem.pos", "ctx.stem.input"],
    frame: { ids: ["ctx.stem.embed", "ctx.stem.pos", "ctx.stem.input"], pad: 1.5 },
    body: () => `
      <p>A transformer has no built-in sense of order. Shuffle the tokens and it computes the same thing, shuffled. With gaps in the image, knowing <em>where</em> each patch sits matters even more.</p>
      <p>So a ${wgt("position embedding")} is added to every token. It is not learned. It is a fixed pattern of sine and cosine waves, half the channels coding the patch's row and half its column, so each grid position gets its own signature.</p>
      <p>Patch embedding plus position gives the encoder's input tokens. They start the <b>residual stream</b>: a running sum that every layer reads from and adds to.</p>`,
  },
  {
    id: "layernorm",
    title: "Layer norm",
    stage: STAGE.layerNorm,
    focus: ["ctx.stem.input", `${L0}.ln1`, `${L0}.ln1p`],
    frame: { ids: ["ctx.stem.input", `${L0}.ln1`, `${L0}.ln1p`], pad: 1.4 },
    body: ({ model }) => `
      <p>The encoder is a stack of ${model.config.enc_depth} identical <b>transformer layers</b>. Each has two halves, self-attention and an MLP, and each half begins by normalising its input.</p>
      <p><b>Layer norm</b> works on one token at a time. It subtracts the mean of that token's ${model.config.enc_dim} values and divides by their standard deviation, then applies a learned scale ${wgt("γ")} and offset ${wgt("β")} per channel.</p>
      <p>This keeps numbers in a steady range however deep the stack gets. Note the arrow: the normalised copy goes off to the side, while the original stays in the residual stream.</p>`,
  },
  {
    id: "qkv",
    title: "Queries, keys and values",
    stage: STAGE.qkv,
    focus: [`${L0}.ln1`, `${L0}.q*`, `${L0}.k*`, `${L0}.v*`],
    frame: { ids: [`${L0}.ln1`, `${L0}.q`, `${L0}.v`, `${L0}.qW`, `${L0}.vW`], pad: 1.15 },
    body: ({ model }) => {
      const a = model.config.enc_dim / model.config.enc_heads;
      return `
      <p>Self-attention lets tokens exchange information. Each token is turned into three new vectors, by three ${wgt("linear maps")}:</p>
      <ul>
        <li><b>Query</b>: what this token is looking for.</li>
        <li><b>Key</b>: what this token can be found by.</li>
        <li><b>Value</b>: what this token passes on if chosen.</li>
      </ul>
      <p>The ${model.config.enc_dim} channels are split into ${model.config.enc_heads} <b>heads</b> of ${a}, marked by the faint dividers. Each head runs its own attention, so different heads can look for different things.</p>`;
    },
  },
  {
    id: "attention",
    title: "Who looks at whom",
    stage: STAGE.attention,
    focus: [`${L0}.q`, `${L0}.k`, `${L0}.attn`],
    frame: { ids: [`${L0}.q`, `${L0}.k`, `${L0}.attn`], pad: 1.15 },
    body: ({ model, trace }) => {
      const a = model.config.enc_dim / model.config.enc_heads;
      const n = trace.masks.context.length;
      return `
      <p>For each head, take one token's query and dot it with every token's key. A large dot product means "this is what I was looking for". Divide by √${a}, then apply <b>softmax</b> so the scores become positive weights that sum to 1.</p>
      <p>That gives an <b>attention map</b>: ${n}×${n} here, one per head. Each <em>column</em> is one token; reading down it shows how that token divides its attention among all the tokens.</p>
      <p>Hover a cell. The white outline on the image is the patch doing the looking, the yellow one is the patch being looked at.</p>
      <p class="aside">The context encoder can only attend among visible patches. It has no idea what the hidden ones hold.</p>`;
    },
  },
  {
    id: "attnout",
    title: "Gathering, and adding back",
    stage: STAGE.attnOut,
    focus: [`${L0}.v`, `${L0}.attn`, `${L0}.mixed`, `${L0}.attnOut`, `${L0}.projW`, `${L0}.projB`, `${L0}.res1`, "ctx.stem.input"],
    frame: { ids: ["ctx.stem.input", `${L0}.v`, `${L0}.attn`, `${L0}.mixed`, `${L0}.res1`], pad: 1.12 },
    body: () => `
      <p>Each token now collects <b>values</b> from the others, weighted by its attention. A token that put 60% of its attention on one neighbour gets 60% of that neighbour's value vector. The heads' results are stacked back into one vector per token.</p>
      <p>One more ${wgt("linear map")} mixes the heads together. Then the result is <em>added</em> to the residual stream, not written over it.</p>
      <p>That addition is the whole idea of a residual stream. Each layer makes an edit. After this one, every visible patch carries a little of what the other visible patches contain.</p>`,
  },
  {
    id: "mlp",
    title: "The MLP",
    stage: STAGE.mlp,
    focus: [`${L0}.res1`, `${L0}.ln2`, `${L0}.ln2p`, `${L0}.fc1`, `${L0}.fc1W`, `${L0}.fc1B`, `${L0}.act`, `${L0}.mlpOut`, `${L0}.fc2W`, `${L0}.fc2B`, `${L0}.res2`],
    frame: { ids: [`${L0}.res1`, `${L0}.fc1W`, `${L0}.act`, `${L0}.res2`], pad: 1.1 },
    body: ({ model }) => {
      const c = model.config.enc_dim;
      const h = c * model.config.mlp_ratio;
      return `
      <p>The second half of the layer works on each token alone. No token sees another here.</p>
      <p>After another layer norm, a ${wgt("linear map")} expands each token from ${c} to ${h} numbers. <b>GELU</b> then bends them: positive values pass almost unchanged, negative ones are pushed toward zero. Compare the two tall blocks side by side and you can see the blue drain out.</p>
      <p>A second ${wgt("linear map")} brings the ${h} back down to ${c}, and that too is added to the residual stream.</p>
      <p>Attention moves information <em>between</em> tokens. The MLP decides what to make of it.</p>`;
    },
  },
  {
    id: "context-rest",
    title: "And again",
    stage: STAGE.contextRest,
    focus: ["img.ctx", "ctx"],
    frame: { ids: ["ctx"], yaw: -0.2, pitch: 0.3, pad: 1.0 },
    body: ({ model, trace }) => `
      <p>The same layer repeats ${model.config.enc_depth - 1} more ${model.config.enc_depth === 2 ? "time" : "times"}, each with its own weights. With every pass a patch's vector describes less of its own pixels and more of its surroundings.</p>
      <p>A final layer norm gives the ${ctx("context embeddings")}: one ${model.config.enc_dim}-number vector for each of the ${trace.masks.context.length} visible patches.</p>
      <p>The context encoder is now finished. It has said everything it can about the part of the image it was shown.</p>`,
  },
  {
    id: "target",
    title: "The target encoder",
    stage: STAGE.target,
    focus: ["img.tgt", "tgt"],
    frame: { ids: ["tgt"], yaw: -0.2, pitch: 0.3, pad: 1.0 },
    body: ({ model }) => {
      const t = model.manifest.training;
      return `
      <p>The ${tgt("target encoder")} has exactly the same architecture, but it reads all ${model.numPatches} patches. Its blocks are wider and its attention maps are ${model.numPatches}×${model.numPatches}.</p>
      <p>Its weights are never trained directly. After every training step they are nudged toward the context encoder's weights: an <b>exponential moving average</b>, here keeping ${num(Number(t.ema_start), 2)} of the old value at first and more as training goes on.</p>
      <p>A slow-moving copy gives the predictor a steady target to aim at. Together with never passing gradients through this side, it is what keeps both encoders from collapsing to the same useless vector for every image.</p>
      <p>Its output is layer-normalised once more, without learned parameters. Those are the answers.</p>`;
    },
  },
  {
    id: "predictor-in",
    title: "The predictor's question",
    stage: STAGE.predictorIn,
    focus: ["ctx.out", "pred.stem"],
    frame: { ids: ["ctx.out", "pred.stem"], pad: 1.2 },
    body: ({ model, trace, block }) => {
      const nt = trace.masks.targets[block].length;
      return `
      <p>The ${prd("predictor")} is a narrower transformer. It gets two kinds of token.</p>
      <p><b>What is known.</b> The ${trace.masks.context.length} context embeddings, projected from ${model.config.enc_dim} channels down to ${model.config.pred_dim}, with their positions added.</p>
      <p><b>What is asked.</b> One ${wgt("mask token")} per target patch: ${nt} for this block. They are all the same learned vector, a blank. The only thing that tells them apart is the ${wgt("position embedding")} added to each. A mask token says: <em>something is at row 3, column 5. What?</em></p>
      <p>The two groups are joined into one sequence, with a divider between them.</p>
      <p class="aside">The predictor runs once per target block. Choose which block to watch with the <b>1 2 3 4</b> buttons in the Input card.</p>`;
    },
  },
  {
    id: "predictor-layers",
    title: "Filling in the blanks",
    stage: STAGE.predictorLayers,
    focus: ["pred.stem.input", "pred.L*"],
    frame: { ids: ["pred.stem.input", "pred.L*"], yaw: -0.15, pitch: 0.2, pad: 1.05 },
    body: ({ model, trace }) => `
      <p>${model.config.pred_depth} transformer layers, built exactly like the encoder's. The mask tokens use attention to pull in whatever the context tokens know that is relevant to their position.</p>
      <p>Look at the attention maps. Left of the divider are the ${trace.masks.context.length} context tokens, right of it the mask tokens. The top-right rectangle of each map is the interesting part: mask tokens reading from context.</p>
      <p>Hover a mask-token column to see on the image which visible patches it is consulting.</p>`,
  },
  {
    id: "prediction",
    title: "The prediction",
    stage: STAGE.predictorOut,
    focus: ["pred.normed", "pred.normp", "pred.predicted", "pred.projW", "pred.projB"],
    frame: { ids: ["pred.normed", "pred.predicted", "pred.projW"], pad: 1.25 },
    body: ({ model }) => `
      <p>After a last layer norm, the context columns are dropped. They were only there to be read from.</p>
      <p>The mask-token columns go through one ${wgt("linear map")} back up to ${model.config.enc_dim} channels, the width of the encoders.</p>
      <p>These are the ${prd("predicted embeddings")}: the predictor's guess at what the target encoder would say about patches that neither it nor the context encoder ever saw.</p>`,
  },
  {
    id: "loss",
    title: "How close?",
    stage: STAGE.loss,
    focus: ["pred.predicted", "loss"],
    frame: { ids: ["pred.predicted", "loss"], pad: 1.9 },
    body: ({ model, trace, block }) => {
      const b = trace.blocks[block];
      const m = model.manifest.metrics;
      return `
      <p>Now the two sides meet. ${prd("Prediction")} on the left, the ${tgt("target encoder's embeddings")} for the same patches on the right, drawn on one colour scale. Between them, the <b class="c-loss">error</b> for every cell.</p>
      <p>For this block the average error, the <b>loss</b>, is <b>${num(b.loss, 3)}</b>. The cosine similarity between prediction and target averages <b>${num(mean(b.cosine))}</b>, where 1 is a perfect match.</p>
      <p>Notice that the prediction is the paler of the two. Where the predictor is unsure it hedges toward an average, and averages are small.</p>
      <p>Across held-out images this model averages ${num(m.cos_prediction_vs_target)}. Against the right patch position in a <em>different</em> image it scores ${num(m.cos_prediction_vs_same_position_other_image)}, so the prediction does depend on the image, not just on where the hole is.</p>
      <p>That is the whole forward pass. No pixel was ever reconstructed. In training this one number is the only signal there is, and the next steps follow it backward.</p>`;
    },
  },
  {
    id: "grad-loss",
    title: "Learning starts at the error",
    display: "gradient",
    stage: BACK_STAGE.loss,
    focus: ["pred.predicted", "pred.projW", "pred.projB", "loss"],
    frame: { ids: ["pred.projW", "pred.predicted", "loss"], pad: 1.5 },
    body: () => `
      <p>Training adds a second pass that runs the other way. It asks of every number in the model: if this were a little larger, would the loss rise or fall, and how fast? The answer is that number's ${grad("gradient")}.</p>
      <p>The colours now mean something new. ${grad("Orange")}: raising this cell would raise the loss. <b class="c-gradient-neg">Blue</b>: raising it would lower the loss. Dark: it hardly matters.</p>
      <p>The pass starts here, at the prediction. For this loss the gradient of each predicted cell is simply its difference from the target, clipped to ±1 and shared out over all the cells. Compare it with the error block beside it.</p>
      <p>The target block has gone grey. The target is taken as a fixed answer. No gradient is sent into it, so the model cannot lower the loss by changing the question.</p>`,
  },
  {
    id: "grad-predictor",
    title: "Back through the predictor",
    display: "gradient",
    stage: BACK_STAGE.predictor,
    focus: ["pred"],
    frame: { ids: ["pred.stem.input", "pred.L*", "pred.normed"], yaw: -0.12, pitch: 0.2, pad: 1.05 },
    body: ({ trace }) => `
      <p>From there the chain rule carries the gradient backward through every operation, in the exact reverse of the order they ran. The arrows have turned round.</p>
      <p>Each activation block now shows the gradient of the loss with respect to its cells. And at every ${wgt("weight matrix")} the pass leaves behind what training is really after: a gradient for each weight. Hover one to read it.</p>
      <p>Look at the last layer's MLP, top right. Only the mask-token columns are lit: the ${trace.masks.context.length} context columns left of the divider were thrown away after this layer, so nothing they did there can change the loss. One step further back, attention spreads the gradient to every column, because the mask tokens read from all of them.</p>
      <p class="aside">Each block has its own colour scale. Gradients shrink and grow by orders of magnitude from block to block; the tooltip gives the real number.</p>`,
  },
  {
    id: "grad-context",
    title: "Into the context encoder",
    display: "gradient",
    stage: BACK_STAGE.context,
    focus: ["ctx", "tgt", "pred.stem.embedded", "pred.stem.embedW", "pred.stem.embedB"],
    frame: { ids: ["ctx", "tgt.L0"], yaw: -0.2, pitch: 0.34, pad: 1.0 },
    body: ({ model }) => `
      <p>The gradient leaves the predictor through the context embeddings and keeps going, back through all ${model.config.enc_depth} layers of the ${ctx("context encoder")} to the patch-embedding weights at the far left.</p>
      <p>This is how the encoder learns to see. Nobody tells it what a church or a dog is. Its only teacher is this signal: <em>your embeddings made the hidden patches harder to predict than they could have been, and here is how.</em></p>
      <p>The tall block on the left is the gradient with respect to the pixels themselves: which visible pixels the loss was most sensitive to.</p>
      <p>Look at the ${tgt("target encoder")} row below. All grey. It takes part in the forward pass and none of the backward one.</p>`,
  },
  {
    id: "update",
    title: "The update",
    display: "delta",
    stage: STAGE.loss,
    focus: ["ctx", "pred", "loss"],
    frame: { ids: ["ctx", "pred", "loss"], yaw: -0.2, pitch: 0.34, pad: 1.0 },
    body: ({ losses, trace }) => `
      <p>Now every weight of the ${ctx("context encoder")} and the ${prd("predictor")} takes a small step against its gradient. That is all learning is.</p>
      <p>Press <b>Train 1 step</b> in the Input card. The weight blocks here no longer show the weights but how far each has <em>moved</em> since you opened the page: dark until you train, then ${grad("orange")} where a weight went up and <b class="c-gradient-neg">blue</b> where it went down.</p>
      <p>${
        losses.length
          ? `You have taken <b>${losses.length}</b> ${losses.length === 1 ? "step" : "steps"}. The loss on this image went from <b>${num(losses[0], 3)}</b> to <b>${num(trace.loss, 3)}</b>.`
          : `The loss on this image is <b>${num(trace.loss, 3)}</b>. Take a few steps and watch it fall.`
      }</p>
      <p class="aside">This is the optimizer the model was trained with (AdamW, here at a fixed rate of ${LEARNING_RATE}), but on one image over and over. So the model is memorising this photo, not learning to see. Real training used a fresh batch of 256 images and fresh masks at each of about 11,000 steps. <b>Reset</b> puts the shipped weights back.</p>`,
  },
  {
    id: "ema",
    title: "The target follows",
    display: "delta",
    stage: STAGE.loss,
    focus: ["tgt", "ctx.L*", "ctx.stem.patchW"],
    frame: { ids: ["ctx", "tgt"], yaw: -0.2, pitch: 0.34, pad: 1.0 },
    body: ({ drift }) => `
      <p>The ${tgt("target encoder")} got no gradient, so gradient descent never touches it. Instead, after every step, each of its weights moves a little toward the matching weight of the ${ctx("context encoder")}:</p>
      <p class="formula">target ← ${EMA} · target + ${num(1 - EMA)} · context</p>
      <p>Its weight blocks are drawn on the same colour scale as the context encoder's above them, so you can compare how far each row has moved.</p>
      <p>${
        drift
          ? `So far the target has moved <b>${pct(drift.ratio)}</b> as far as the context encoder, and the two movements are <b>${num(drift.alignment)}</b> alike (1 would be the same direction). Take more steps and watch both numbers climb.`
          : "Take some training steps in the Input card, then come back to this step."
      } In the first few steps the target is mostly closing a small gap that training left between the two encoders. After that it trails the context encoder's new moves, always behind and always smoother.</p>
      <p>An average over many past versions is steadier than any one of them. That gives the predictor a target that does not lurch about, and it is half of what stops the two encoders from agreeing on one meaningless answer for every image. The other half you just saw: no gradient into the target.</p>
      <p class="aside">In the real run the ${EMA} rose toward 1 as training went on, so the target moved ever more slowly.</p>`,
  },
  {
    id: "explore",
    title: "What you keep",
    stage: STAGE.loss,
    focus: null,
    frame: { ids: ["img", "ctx", "tgt", "pred", "loss"], yaw: 0.22, pitch: 0.36, pad: 0.96 },
    body: ({ model }) => {
      const m = model.manifest.metrics;
      return `
      <p>When training ends, the predictor and the masking game are thrown away. What you keep is the <b>encoder</b>. To predict hidden regions in embedding space it had to learn what images contain, without a single label.</p>
      <p>This nano model has ${Math.round(m.trainable_parameters / 1000)}k trainable weights and trained for ${Math.round(m.train_minutes)} minutes on a CPU, on ${String(model.manifest.training.dataset).split(",")[0]}. A linear classifier on its frozen features names the right one of 10 classes ${pct(m.linear_probe_top1)} of the time. The same network before training manages ${pct(m.linear_probe_top1_untrained)}, and guessing gets 10%. Everything in between it learned from this game alone.</p>
      <p>The I-JEPA in the paper is the same three parts at scale: a ViT-Huge of about 630 million weights on 224×224 images.</p>
      <p><b>See it used:</b> switch to the <b>Inference</b> tab at the top. Or explore here: drag to pan, right-drag to rotate, scroll to zoom, hover any cell for its value.</p>`;
    },
  },
];

const top3 = (c: StepContext) =>
  [...c.inference.probs.keys()]
    .sort((a, b) => c.inference.probs[b] - c.inference.probs[a])
    .slice(0, 3)
    .map((i) => `${c.model.manifest.classes[i]} ${pct(c.inference.probs[i])}`)
    .join(", ");

/** Inference: the trained encoder on a whole image, read out by a linear probe. */
export const INFER_STEPS: Step[] = [
  {
    id: "inference",
    title: "Using the encoder",
    stage: INFER_STAGE.probe,
    focus: null,
    frame: { ids: ["inf", "enc", "probe"], yaw: -0.3, pitch: 0.3, pad: 1.0 },
    body: ({ model }) => `
      <p>Training is over. The masks, the ${prd("predictor")} and the loss existed only to give the encoder something to learn from, and now they are gone.</p>
      <p>What is left is one network: the <b class="c-target">encoder</b>. Give it an image and it returns an embedding for every patch. That is inference for a JEPA. It does not generate anything and it does not, by itself, classify anything. It describes.</p>
      <p>To show that the description is worth something, this view adds the smallest possible reader on top: a ${out("linear probe")} that guesses which of ${model.manifest.classes.length} classes the photo belongs to.</p>
      <p class="aside">This is the target encoder's set of weights, the one the I-JEPA paper evaluates with. Compare the picture with the Training tab: one row instead of two, and no predictor.</p>`,
  },
  {
    id: "inf-image",
    title: "The whole image",
    stage: INFER_STAGE.tokens,
    focus: ["inf.img", "enc.stem"],
    frame: { ids: ["inf.img", "enc.stem"], pad: 1.12 },
    body: ({ model }) => `
      <p>Nothing is hidden this time. All ${model.numPatches} patches are flattened, multiplied by the ${wgt("patch embedding weights")}, and given their ${wgt("position embedding")}, exactly as in training.</p>
      <p>These are the same weights you saw in the target encoder's row. Nothing about the network changes between training and use. Only what is fed to it, and what is done with what comes out.</p>`,
  },
  {
    id: "inf-layers",
    title: "Through the layers",
    stage: INFER_STAGE.layers,
    focus: ["enc.stem.input", "enc.L*"],
    frame: { ids: ["enc.stem.input", "enc.L*"], yaw: -0.2, pitch: 0.3, pad: 1.0 },
    body: ({ model }) => `
      <p>${model.config.enc_depth} transformer layers, each with attention below the residual stream and an MLP above it. With all ${model.numPatches} patches present, every attention map is ${model.numPatches}×${model.numPatches}.</p>
      <p>Hover an attention map and watch the image: you can see which patches each patch draws on. No label ever told the model which parts of a photo belong together. Predicting hidden regions did.</p>`,
  },
  {
    id: "inf-features",
    title: "One vector per patch",
    stage: INFER_STAGE.output,
    focus: ["enc.out", "enc.normp"],
    frame: { ids: ["enc.out", "enc.normp"], pad: 1.7 },
    body: ({ model }) => `
      <p>After a final layer norm, this is the encoder's answer: ${model.numPatches} columns, one ${model.config.enc_dim}-number ${tgt("embedding")} per patch.</p>
      <p>This block is the product. A real system would hand it to whatever comes next: a classifier, a detector, a planner, another model. In the JEPA line of work, the same idea applied to video gives embeddings a robot can plan with.</p>
      <p>Hover a column to see which patch it describes.</p>`,
  },
  {
    id: "inf-probe",
    title: "A linear probe",
    stage: INFER_STAGE.probe,
    focus: ["enc.out", "probe"],
    frame: { ids: ["probe"], pad: 1.25 },
    body: (c) => {
      const { model, inference, label } = c;
      const m = model.manifest.metrics;
      const guess = model.manifest.classes[inference.top];
      const k = model.manifest.classes.length;
      return `
      <p>How good are those embeddings? The standard test is deliberately crude. Average the patch embeddings into one vector, then apply a single ${wgt("linear map")}: ${k} rows of weights, one per class. No hidden layers. If a straight line through embedding space can separate the classes, the encoder has already done the hard part.</p>
      <p>Softmax turns the ${k} scores into ${out("probabilities")}. For this photo: <b>${top3(c)}</b>.</p>
      <p>The label says <b>${label}</b>. The probe says <b>${guess}</b>. ${guess === label ? "Right." : "Wrong, and it is worth seeing it be wrong."}</p>
      <p>Over the 3,925 held-out photos it is right ${pct(m.linear_probe_top1)} of the time. The same probe on an untrained encoder gets ${pct(m.linear_probe_top1_untrained)}; chance is ${pct(1 / k)}. Try the other images in the Input card.</p>
      <p class="aside">Only the probe's ${k * model.config.enc_dim + k} numbers ever saw a label. The encoder's ${Math.round(m.trainable_parameters / 1000)}k came from the masking game alone.</p>`;
    },
  },
];

export type Mode = "train" | "infer";
export const STEPS: Record<Mode, Step[]> = { train: TRAIN_STEPS, infer: INFER_STEPS };
