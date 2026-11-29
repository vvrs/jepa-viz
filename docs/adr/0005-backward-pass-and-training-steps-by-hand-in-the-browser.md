# The backward pass and training steps are written by hand and run in the browser

The training view has to show a gradient for every activation and weight, and weights actually moving. We wrote the backward pass by hand (`src/model/backward.ts`), mirroring the forward pass operation by operation, and a small trainer (`src/model/train.ts`) that applies AdamW and the target encoder's moving average to the weights in place. A step takes about 25 ms, so the viewer can press a button and watch the loss fall.

The alternative was to precompute gradients in PyTorch and ship them. That would fix the image and the masks, and the weights could only pretend to move. A JavaScript autograd library would have saved the derivation but hides the per-operation gradients the picture needs, behind an API built to return only the final ones.

## Consequences

- Hand-derived gradients are easy to get subtly wrong. `tests/parity.test.ts` compares the gradient of every trainable tensor with PyTorch's autograd on a reference input; `training/export.py` writes that reference. Any change to `backward.ts` or to the forward pass must keep it passing.
- The trainer is real but small: one image per step, a fixed learning rate, and a moving-average rate of 0.99 so the target encoder's drift is visible. The walkthrough says so. It makes the model memorise one photo and is not a way to improve the shipped weights.
- Training steps change the weights that Inference mode reads, while the linear probe stays fitted to the shipped weights. The Input card says when the two are out of step, and Reset restores them.
- The linear probe is fitted in `training/export.py`, not in the browser, and its standardisation is folded into its weights. The probe's accuracy figure comes from the training run.
