import "./style.css";
import type { JepaGrads } from "./model/backward";
import { runInference, type InferenceTrace } from "./model/inference";
import type { JepaTrace, Masks } from "./model/jepa";
import { NUM_TARGETS, sampleMasks } from "./model/masking";
import { Trainer } from "./model/train";
import { loadModel, type Model } from "./model/weights";
import { buildInferenceLayout, buildLayout, clearWeightTextures } from "./scene/layout";
import { withDeltas, withGradients } from "./scene/overlay";
import { View } from "./scene/view";
import { Inputs, loadSamples, sampleRgb, type Samples } from "./ui/inputs";
import { Tooltip } from "./ui/tooltip";
import { STEPS, type Mode, type Step } from "./walkthrough/steps";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

interface State {
  mode: Mode;
  /** Where each walkthrough was left, so switching tabs returns to it. */
  stepOf: Record<Mode, number>;
  sample: number;
  seed: number;
  masks: Masks;
  block: number;
}

function start(model: Model, samples: Samples): void {
  const wanted = new URLSearchParams(location.hash.slice(1)).get("step");
  const state: State = { mode: "train", stepOf: { train: 0, infer: 0 }, sample: 0, seed: 4, masks: sampleMasks(4, model.grid), block: 0 };
  for (const mode of ["train", "infer"] as const) {
    const i = STEPS[mode].findIndex((s) => s.id === wanted);
    if (i >= 0) {
      state.mode = mode;
      state.stepOf[mode] = i;
    }
  }
  const trainer = new Trainer(model);
  let trace: JepaTrace;
  let grads: JepaGrads;
  let inference: InferenceTrace;
  /** Which layout is on screen: the mode plus what the blocks are painted with. A change means a different picture. */
  let drawn = "";
  let training = false;
  let dots: HTMLLIElement[] = [];

  const steps = (): Step[] => STEPS[state.mode];
  const step = (): Step => steps()[state.stepOf[state.mode]];
  const picture = () => `${state.mode}:${step().display ?? "forward"}`;
  const label = () => samples.labels[state.sample];

  const view = new View($("canvas"));
  const tooltip = new Tooltip($("tooltip"), model.grid);
  view.onHover = (h) => {
    tooltip.show(h, state.mode === "train" ? state.masks : null, $("stage").getBoundingClientRect(), $("inputs").getBoundingClientRect());
    inputs.highlight(h?.patch ?? -1, h?.patch2 ?? -1);
  };
  view.rightInset = () => ($("inputs").classList.contains("closed") || $("stage").clientWidth < 900 ? 0 : $("inputs").offsetWidth + 24);
  new MutationObserver(() => {
    view.resize();
    view.frameOn(step().frame);
  }).observe($("inputs"), { attributes: true, attributeFilter: ["class"] });

  const m = model.manifest.metrics;
  $("tagline").textContent = `A nano I-JEPA · ${Math.round(m.trainable_parameters / 1000)}k weights · computed live in your browser`;

  const renderStory = () => {
    const i = state.stepOf[state.mode];
    $("step-count").textContent = `${i + 1} / ${steps().length}`;
    $("step-title").textContent = step().title;
    $("step-body").innerHTML = step().body({ model, trace, block: state.block, inference, label: label(), losses: trainer.history, drift: trainer.drift() });
    dots.forEach((d, k) => {
      d.classList.toggle("on", k === i);
      d.classList.toggle("done", k < i);
    });
    $<HTMLButtonElement>("prev").disabled = i === 0;
    $<HTMLButtonElement>("next").disabled = i === steps().length - 1;
  };

  const reframe = () => view.frameOn(step().frame);

  const inputs = new Inputs($("inputs"), samples, model.grid, NUM_TARGETS, {
    onSample: (i) => {
      state.sample = i;
      recompute();
    },
    onResample: () => {
      state.seed += 1;
      state.masks = sampleMasks(state.seed, model.grid);
      recompute();
      reframe(); // the context changed size, so every block moved
    },
    onBlock: (k) => {
      state.block = k;
      recompute();
    },
    onToggleContext: (p) => {
      const k = state.masks.targets.findIndex((t) => t.includes(p));
      if (k >= 0) {
        state.block = k;
      } else {
        const has = state.masks.context.includes(p);
        if (has && state.masks.context.length <= 2) return;
        const context = has ? state.masks.context.filter((q) => q !== p) : [...state.masks.context, p].sort((a, b) => a - b);
        state.masks = { ...state.masks, context };
      }
      recompute();
      reframe();
    },
    onTrain: (n) => void train(n),
    onReset: () => {
      trainer.reset();
      clearWeightTextures();
      recompute();
    },
  });

  /** Run the model on the current input and redraw. `fresh` starts the new picture hidden, for the step to reveal. */
  function recompute(fresh = false): void {
    const rgb = sampleRgb(samples, state.sample);
    ({ trace, grads } = trainer.analyse(rgb, state.masks));
    inference = runInference(model, rgb);
    if (state.mode === "infer") {
      view.setLayout(buildInferenceLayout(model, inference, rgb, label()), fresh);
    } else {
      const forward = buildLayout(model, trace, rgb, state.block);
      const display = step().display ?? "forward";
      view.setLayout(display === "gradient" ? withGradients(forward, grads, trainer.grads, state.block) : display === "delta" ? withDeltas(forward, trainer.delta()) : forward, fresh);
    }
    inputs.update(state.sample, state.masks, state.block, trace);
    inputs.updateTraining(trainer.history, trace.loss);
    inputs.updatePrediction(inference, model.manifest.classes, label(), trainer.steps);
    renderStory();
  }

  /** Take training steps on the current image, redrawing after each so the change can be watched. */
  async function train(n: number): Promise<void> {
    if (training) return;
    training = true;
    inputs.setBusy(true);
    for (let i = 0; i < n; i++) {
      trainer.step(sampleRgb(samples, state.sample), state.masks);
      clearWeightTextures();
      if (i === n - 1) inputs.setBusy(false);
      recompute();
      await nextFrame();
    }
    training = false;
  }

  function goTo(i: number, immediate = false): void {
    const next = Math.min(steps().length - 1, Math.max(0, i));
    const forward = next === state.stepOf[state.mode] + 1;
    state.stepOf[state.mode] = next;
    if (picture() !== drawn) {
      // a different mode, or the same blocks painted with something else: start it hidden so it can sweep in
      drawn = picture();
      recompute(true);
    }
    view.setStage(step().stage, forward && !immediate);
    view.setFocus(step().focus);
    view.frameOn(step().frame, immediate);
    renderStory();
    $("story").scrollTop = 0;
    history.replaceState(null, "", `#step=${step().id}`);
  }

  function setMode(mode: Mode, immediate = false): void {
    state.mode = mode;
    document.body.dataset.mode = mode;
    for (const b of document.querySelectorAll<HTMLButtonElement>("#modes button")) b.setAttribute("aria-selected", String(b.dataset.mode === mode));
    $("dots").replaceChildren();
    dots = steps().map((s, k) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.title = `${k + 1}. ${s.title}`;
      b.setAttribute("aria-label", b.title);
      b.addEventListener("click", () => goTo(k));
      li.appendChild(b);
      $("dots").appendChild(li);
      return li;
    });
    goTo(state.stepOf[mode], immediate);
  }

  for (const b of document.querySelectorAll<HTMLButtonElement>("#modes button")) b.addEventListener("click", () => setMode(b.dataset.mode as Mode));
  $("prev").addEventListener("click", () => goTo(state.stepOf[state.mode] - 1));
  $("next").addEventListener("click", () => goTo(state.stepOf[state.mode] + 1));
  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === " " && e.target instanceof HTMLButtonElement) return; // space presses the focused button
    const i = state.stepOf[state.mode];
    const inTraining = state.mode === "train";
    if (e.key === "ArrowRight" || e.key === " ") goTo(i + 1);
    else if (e.key === "ArrowLeft") goTo(i - 1);
    else if (e.key === "Home") goTo(0);
    else if (e.key === "End") goTo(steps().length - 1);
    else if (e.key === "f" || e.key === "F") reframe();
    else if (inTraining && (e.key === "m" || e.key === "M")) inputs.events.onResample();
    else if (inTraining && (e.key === "t" || e.key === "T")) inputs.events.onTrain(1);
    else if (inTraining && /^[1-9]$/.test(e.key) && Number(e.key) <= NUM_TARGETS) inputs.events.onBlock(Number(e.key) - 1);
    else return;
    e.preventDefault();
  });

  if ($("stage").clientWidth < 900) $("inputs").classList.add("closed"); // on a narrow screen the card would cover the model
  view.resize();
  setMode(state.mode, true);
  $("loading").remove();
}

async function main(): Promise<void> {
  const base = `${import.meta.env.BASE_URL}model`;
  try {
    if (!document.createElement("canvas").getContext("webgl2")) throw new Error("This page needs WebGL 2, which this browser did not provide.");
    const [model, samples] = await Promise.all([loadModel(base), loadSamples(base)]);
    start(model, samples);
  } catch (err) {
    $("loading").textContent = `Could not start: ${err instanceof Error ? err.message : String(err)}`;
    $("loading").classList.add("error");
    throw err;
  }
}

void main();
