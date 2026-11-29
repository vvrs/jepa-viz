# jepa-viz

Interactive 3D walkthrough of a JEPA model. A small I-JEPA runs on one image in the browser, and every tensor it computes is drawn as a block of cells the viewer can step through, hover and change. It shows one training step (forward pass, backward pass, both updates) and inference (the trained encoder read by a linear probe).

## Language

### The model

**Nano I-JEPA**:
The small image JEPA this project trains and draws: the same three networks as the I-JEPA paper, sized so every tensor fits on screen.
_Avoid_: the model, tiny JEPA, toy model

**Context encoder**:
The vision transformer that reads only the context patches and is trained by gradient descent.
_Avoid_: online encoder, student, x-encoder

**Target encoder**:
The vision transformer that reads the whole image and whose weights are a moving average of the context encoder's.
_Avoid_: EMA encoder, teacher, momentum encoder, y-encoder

**Predictor**:
The narrow transformer that turns context embeddings plus mask tokens into predicted embeddings for one target block.
_Avoid_: decoder, head

**Patch**:
One cell of the grid the image is cut into, numbered in raster order.
_Avoid_: tile, cell (a cell is one number, see below)

**Token**:
The vector that stands for one patch inside a network. A network's tokens are listed in a fixed order and each maps back to a patch.
_Avoid_: patch (once it is a vector), position

**Masks**:
The split of patches for one run: the context, and the target blocks.
_Avoid_: mask (singular) for the whole split

**Context**:
The patches the context encoder is given: one large rectangle minus every patch that belongs to a target block.
_Avoid_: visible set, context block (the block is the rectangle before removal)

**Target block**:
A rectangle of patches whose embeddings the predictor must produce. There are four per run and the predictor runs once for each.
_Avoid_: target (alone), mask block, bare "block"

**Mask token**:
The single learned vector the predictor receives in place of each target patch, told apart only by the position embedding added to it.
_Avoid_: blank, placeholder, query token

**Embedding**:
A network's output vector for one patch. Context embeddings come from the context encoder, target embeddings from the target encoder after an unlearned layer norm, predicted embeddings from the predictor.
_Avoid_: feature, representation, latent

**Residual stream**:
The running sum of token vectors that each layer reads from and adds to.
_Avoid_: hidden state, trunk

**Training step**:
One forward pass, one backward pass, one update of the context encoder and predictor, and one moving-average update of the target encoder.
_Avoid_: iteration, epoch (an epoch is a pass over the dataset)

**Forward pass**:
Computing every tensor from the image to the loss.
_Avoid_: inference (inference has no masks, predictor or loss)

**Backward pass**:
Computing the gradient of every tensor the loss depends on, from the loss back to the pixels.
_Avoid_: backprop (as a noun for the picture), reverse pass

**Gradient**:
How the loss would change if one number grew: d loss / d that number. Every activation and every weight of the context encoder and predictor has one; nothing in the target encoder does.
_Avoid_: delta, error signal, sensitivity

**Inference**:
Running one trained encoder on a whole image to get its embeddings. No masks, no predictor, no loss.
_Avoid_: using "inference" for the forward pass of a training step

**Linear probe**:
A single linear map from the averaged patch embeddings to class scores, fitted with labels while the encoder stays frozen. The standard test of how good the embeddings are.
_Avoid_: classifier head, readout, fine-tuning (fine-tuning changes the encoder)

**Shipped weights**:
The weights in `public/model/`, as training in Python left them. Training steps taken in the browser start from these and Reset returns to them.
_Avoid_: original weights, checkpoint

### The picture

**Trace**:
Every tensor one forward pass produced, kept so it can be drawn.
_Avoid_: activations (too narrow: a trace also holds the masks and the loss), cache

**Block**:
One tensor drawn as a box of cells. Tokens run along its x axis and channels along y.
_Avoid_: tensor (when you mean the drawn thing), slab, panel

**Cell**:
One number inside a block, drawn as one small square.
_Avoid_: pixel (pixels belong to the input image), element

**Row**:
A network laid out left to right along its residual stream. The context encoder and predictor share the top row; the target encoder is the bottom row.
_Avoid_: tower, lane, column

**Layout**:
The list of blocks, arrows and headings with their positions, computed from a trace.
_Avoid_: scene (the scene is three.js's), graph

**Role**:
What a block holds, which decides its colour: context, target, predictor, weight, image, loss, gradient (backward-pass quantities and weight changes) or output (the probe's scores).
_Avoid_: kind, type, colour group

**Stage**:
A block's place in the order of computation. The walkthrough reveals blocks stage by stage.
_Avoid_: phase, order

**Mode**:
Which walkthrough is on screen: Training or Inference. Each has its own layout and its own steps.
_Avoid_: tab, view, page

**Display**:
What a step paints the blocks with: values (forward), gradients, or change since the shipped weights (delta). Positions do not change between displays.
_Avoid_: pass (a pass is a computation, a display is a picture), overlay, layer

**Inert**:
Said of a block the backward pass never reaches, drawn grey in the gradient display: the target encoder's blocks, the images, the fixed position embeddings.
_Avoid_: frozen (the target encoder does move, by moving average), disabled

**Step**:
One screen of the walkthrough: its text, the stage it reveals, the blocks it keeps in focus, and its camera framing.
_Avoid_: slide, phase, page

**Focus**:
The blocks a step keeps bright while the rest fade.
_Avoid_: highlight (highlight is the hovered token), selection
