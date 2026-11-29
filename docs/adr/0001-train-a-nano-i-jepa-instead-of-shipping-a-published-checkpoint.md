# Train a nano I-JEPA instead of shipping a published checkpoint

The walkthrough draws every cell of every tensor, so the model has to be small enough to read on screen and to run on a CPU in the browser. The published I-JEPA checkpoints start at ViT-Huge, about 630 million weights. We train our own nano I-JEPA (`training/`) and commit its weights to `public/model/`, the way `llm-viz` leads with a nano-GPT. It has the three networks, the multi-block masking, the smooth-L1 loss on layer-normalised targets and the moving-average target encoder of `facebookresearch/ijepa`, at 48 channels, 3 encoder layers and an 8x8 patch grid.

It trains on Imagenette (10 ImageNet classes, 9,469 images, shrunk to 64x64) because that downloads in seconds and trains in half an hour without a GPU. The cost is that the model is weak next to the paper's: the walkthrough states its linear-probe accuracy instead of implying more.

A larger variant (64 channels, 4 encoder layers, 4 heads; `--enc-dim 64 --enc-depth 4 --enc-heads 4 --pred-dim 32 --pred-heads 4`) reached 63% linear-probe accuracy against this one's 56%. We kept the smaller model: it draws in about 270 blocks instead of 340, and being readable is the point.

## Consequences

- Two details of the official mask sampler are changed for the 8x8 grid, and `training/masks.py` says why. A reader comparing against the paper's code will find them there.
- The sample images in `public/model/samples.bin` come from Imagenette's validation split, which is ImageNet data. That is fine on a personal machine and needs a second look before the repository is published.
- The sizes are read from the weights' manifest. A bigger or smaller model needs retraining and exporting, and no change to the browser code.
