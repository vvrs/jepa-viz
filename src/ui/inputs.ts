/**
 * The Input card. Always: choose the image. In the training view: redraw or edit the masks, choose the
 * target block to watch, and take training steps. In the inference view: read the probe's answer.
 */
import type { InferenceTrace } from "../model/inference";
import type { JepaTrace, Masks } from "../model/jepa";
import { css, ROLE, TARGET_TINTS } from "../scene/colors";

export interface Samples {
  size: number;
  count: number;
  labels: string[];
  data: Uint8Array;
}

export async function loadSamples(base: string): Promise<Samples> {
  const [meta, bin] = await Promise.all([fetch(`${base}/samples.json`).then((r) => r.json()), fetch(`${base}/samples.bin`).then((r) => r.arrayBuffer())]);
  return { ...meta, data: new Uint8Array(bin) };
}

export function sampleRgb(s: Samples, i: number): Uint8Array {
  const n = s.size * s.size * 3;
  return s.data.subarray(i * n, (i + 1) * n);
}

function drawRgb(canvas: HTMLCanvasElement, rgb: Uint8Array, size: number): void {
  canvas.width = canvas.height = size;
  const g = canvas.getContext("2d")!;
  const img = g.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    img.data[i * 4] = rgb[i * 3];
    img.data[i * 4 + 1] = rgb[i * 3 + 1];
    img.data[i * 4 + 2] = rgb[i * 3 + 2];
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
}

export interface InputEvents {
  onSample(i: number): void;
  onResample(): void;
  onBlock(k: number): void;
  onToggleContext(patch: number): void;
  /** Take this many training steps on the current image and masks. */
  onTrain(steps: number): void;
  /** Put the shipped weights back. */
  onReset(): void;
}

export class Inputs {
  private thumbs: HTMLButtonElement[] = [];
  private grid: HTMLDivElement;
  private gridImage: HTMLCanvasElement;
  private cells: HTMLButtonElement[] = [];
  private blocks: HTMLButtonElement[] = [];
  private readout: HTMLDivElement;
  private caption: HTMLDivElement;
  private trainStatus: HTMLDivElement;
  private spark: HTMLCanvasElement;
  private trainButtons: HTMLButtonElement[];
  private prediction: HTMLDivElement;
  private drift: HTMLDivElement;

  constructor(
    host: HTMLElement,
    private samples: Samples,
    private gridSize: number,
    numTargets: number,
    readonly events: InputEvents,
  ) {
    const ev = events;
    host.innerHTML = `
      <button class="card-head" aria-expanded="true"><span>Input</span><span class="chev">▾</span></button>
      <div class="card-body">
        <div class="thumbs"></div>
        <div class="caption"></div>
        <div class="mask-row">
          <div class="mask-grid"><canvas></canvas></div>
          <div class="mask-side">
            <button class="primary resample" title="Draw new context and target blocks (M)">New masks</button>
            <div class="field">Target block</div>
            <div class="blocks"></div>
            <div class="key"><i class="sw context"></i>context</div>
            <div class="key"><i class="sw target"></i>targets</div>
            <div class="key"><i class="sw unused"></i>unused</div>
          </div>
        </div>
        <div class="readout"></div>
        <div class="train">
          <div class="field">Train on this image</div>
          <div class="train-row">
            <button class="primary" data-steps="1" title="One forward pass, one backward pass, one update (T)">Train 1 step</button>
            <button class="primary" data-steps="25">× 25</button>
            <button class="primary reset" title="Put the shipped weights back">Reset</button>
          </div>
          <canvas class="spark" width="264" height="36"></canvas>
          <div class="train-status"></div>
        </div>
        <div class="prediction"></div>
        <div class="drift"></div>
      </div>`;
    const head = host.querySelector<HTMLButtonElement>(".card-head")!;
    head.addEventListener("click", () => {
      const open = host.classList.toggle("closed");
      head.setAttribute("aria-expanded", String(!open));
    });

    const thumbs = host.querySelector<HTMLDivElement>(".thumbs")!;
    for (let i = 0; i < samples.count; i++) {
      const b = document.createElement("button");
      b.title = samples.labels[i];
      b.setAttribute("aria-label", `Image ${i + 1}: ${samples.labels[i]}`);
      const c = document.createElement("canvas");
      drawRgb(c, sampleRgb(samples, i), samples.size);
      b.appendChild(c);
      b.addEventListener("click", () => ev.onSample(i));
      thumbs.appendChild(b);
      this.thumbs.push(b);
    }
    this.caption = host.querySelector(".caption")!;

    this.grid = host.querySelector(".mask-grid")!;
    this.gridImage = this.grid.querySelector("canvas")!;
    this.grid.style.setProperty("--n", String(gridSize));
    for (let p = 0; p < gridSize * gridSize; p++) {
      const c = document.createElement("button");
      c.addEventListener("click", () => ev.onToggleContext(p));
      this.grid.appendChild(c);
      this.cells.push(c);
    }

    const blocks = host.querySelector<HTMLDivElement>(".blocks")!;
    for (let k = 0; k < numTargets; k++) {
      const b = document.createElement("button");
      b.textContent = String(k + 1);
      b.title = `Watch the predictor fill in target block ${k + 1} (key ${k + 1})`;
      b.style.setProperty("--tint", css(TARGET_TINTS[k % TARGET_TINTS.length]));
      b.addEventListener("click", () => ev.onBlock(k));
      blocks.appendChild(b);
      this.blocks.push(b);
    }
    host.querySelector(".resample")!.addEventListener("click", () => ev.onResample());
    this.readout = host.querySelector(".readout")!;
    this.trainStatus = host.querySelector(".train-status")!;
    this.spark = host.querySelector(".spark")!;
    this.trainButtons = [...host.querySelectorAll<HTMLButtonElement>(".train-row button")];
    for (const b of this.trainButtons) b.addEventListener("click", () => (b.dataset.steps ? ev.onTrain(Number(b.dataset.steps)) : ev.onReset()));
    this.prediction = host.querySelector(".prediction")!;
    this.drift = host.querySelector(".drift")!;
  }

  /** Disable the training buttons while a run of steps is in flight. */
  setBusy(busy: boolean): void {
    for (const b of this.trainButtons) b.disabled = busy;
  }

  /** The training section: steps taken and the loss after each. `current` is the loss right now. */
  updateTraining(losses: number[], current: number): void {
    const g = this.spark.getContext("2d")!;
    const { width: w, height: h } = this.spark;
    g.clearRect(0, 0, w, h);
    const series = [...losses, current];
    this.trainStatus.textContent = losses.length ? `${losses.length} ${losses.length === 1 ? "step" : "steps"} · loss, all blocks: ${losses[0].toFixed(3)} → ${current.toFixed(3)}` : `No steps yet · loss, all blocks: ${current.toFixed(3)}`;
    this.trainButtons[2].disabled = losses.length === 0;
    if (series.length < 2) return;
    const max = Math.max(...series);
    const min = Math.min(...series);
    const y = (v: number) => 4 + (h - 8) * (1 - (v - min) / (max - min || 1));
    g.strokeStyle = css(ROLE.gradient.pos);
    g.lineWidth = 2;
    g.lineJoin = "round";
    g.beginPath();
    series.forEach((v, i) => (i ? g.lineTo((i / (series.length - 1)) * w, y(v)) : g.moveTo(0, y(v))));
    g.stroke();
  }

  /** The inference section: the probe's probability for each class, and whether its top guess is right. */
  updatePrediction(inf: InferenceTrace, classes: string[], label: string, trained: number): void {
    const order = [...inf.probs.keys()].sort((a, b) => inf.probs[b] - inf.probs[a]);
    const guess = classes[inf.top];
    this.prediction.innerHTML =
      `<div class="field">Linear probe says</div><div class="verdict ${guess === label ? "right" : "wrong"}"><b>${guess}</b><span>${guess === label ? "correct" : `label: ${label}`}</span></div>` +
      order
        .map((i) => {
          const pc = inf.probs[i] * 100;
          return `<div class="prob${i === inf.top ? " top" : ""}${classes[i] === label ? " true" : ""}"><span>${classes[i]}</span><i style="--p:${pc.toFixed(1)}%"></i><em>${pc.toFixed(0)}%</em></div>`;
        })
        .join("");
    this.drift.textContent = trained ? `The encoder has taken ${trained} extra training ${trained === 1 ? "step" : "steps"} in this page. The probe was fitted to the shipped weights; Reset in the Training tab restores them.` : "";
  }

  /** Outline the patch under the cursor in the 3D view (white), and the one it attends to (yellow). */
  highlight(patch: number, patch2: number): void {
    this.cells.forEach((c, p) => {
      c.classList.toggle("hi", p === patch);
      c.classList.toggle("hi2", p === patch2 && p !== patch);
    });
  }

  update(sample: number, masks: Masks, block: number, trace: JepaTrace): void {
    this.thumbs.forEach((t, i) => t.classList.toggle("on", i === sample));
    this.caption.textContent = `${this.samples.labels[sample]} · image ${sample + 1} of ${this.samples.count}`;
    drawRgb(this.gridImage, sampleRgb(this.samples, sample), this.samples.size);
    const context = new Set(masks.context);
    this.cells.forEach((c, p) => {
      const k = masks.targets[block].includes(p) ? block : masks.targets.findIndex((t) => t.includes(p));
      c.classList.remove("target", "sel", "context", "unused");
      c.classList.add(...(k >= 0 ? (k === block ? ["target", "sel"] : ["target"]) : [context.has(p) ? "context" : "unused"]));
      c.style.setProperty("--tint", css(k >= 0 ? TARGET_TINTS[k % TARGET_TINTS.length] : ROLE.context.pos));
      const where = `row ${Math.floor(p / this.gridSize) + 1}, col ${(p % this.gridSize) + 1}`;
      const i = k === block ? masks.targets[block].indexOf(p) : -1;
      c.title = k >= 0 ? `${where}: target block ${k + 1}${i >= 0 ? ` · cosine ${trace.blocks[block].cosine[i].toFixed(2)}` : ""}` : context.has(p) ? `${where}: context. Click to hide it.` : `${where}: unused. Click to add it to the context.`;
    });
    this.blocks.forEach((b, k) => b.classList.toggle("on", k === block));
    const b = trace.blocks[block];
    const cos = b.cosine.reduce((s, v) => s + v, 0) / b.cosine.length;
    this.readout.innerHTML = `
      <div><span>context</span><b>${masks.context.length} patches</b></div>
      <div><span>block ${block + 1}</span><b>${masks.targets[block].length} patches</b></div>
      <div><span>its loss</span><b>${b.loss.toFixed(3)}</b></div>
      <div><span>cosine</span><b>${cos.toFixed(2)}</b></div>`;
  }
}
