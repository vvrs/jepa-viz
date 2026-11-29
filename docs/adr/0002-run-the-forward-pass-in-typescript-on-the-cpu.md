# Run the forward pass in TypeScript on the CPU

The browser recomputes the whole model whenever the viewer changes the image or the masks, and it needs every intermediate tensor, not only the output. We wrote the forward pass by hand in TypeScript over `Float32Array` (`src/model/`), about 250 lines, which returns a trace holding all of them. One run takes a few milliseconds at this model size.

We did not use ONNX Runtime or a WebGPU library, because getting dozens of internal tensors out of an exported graph is more work than writing the transformer, and they would add megabytes to a page whose model is under one. We did not compute on the GPU in shaders as `llm-viz` does, because that buys speed this model does not need and makes values hard to read back for tooltips.

## Consequences

The model now exists twice: `training/model.py` and `src/model/jepa.ts`. `tests/parity.test.ts` holds them together by comparing the browser's output with PyTorch's on a reference input that `training/export.py` writes. A change to either side that the test does not catch is a bug in the test.

ADR 0005 extends this to the backward pass.
