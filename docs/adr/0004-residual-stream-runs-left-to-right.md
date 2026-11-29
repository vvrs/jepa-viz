# The residual stream runs left to right, with attention below and the MLP above

The first layout followed `llm-viz`: one tower per network, computation flowing down the page. With two encoders and a predictor the result was six times taller than wide, a thin spine on a landscape screen. We turned it: each network is a row whose residual stream runs left to right, and in every layer the attention branch hangs below the stream and the MLP branch rises above it. The context encoder and predictor share the top row, the target encoder is the bottom row, and the two meet at the right where prediction is compared with target.

This gives roughly a 2:1 footprint. It also makes the residual stream a visible line with edits leaving and rejoining it, which is the idea the walkthrough is trying to teach.

## Consequences

- Tokens still run along x and channels along y inside every block, so a token's column no longer lines up from block to block along the stream. Hover highlighting carries that link instead.
- Weights sit to the left of the block they produce with their rows aligned. Layer spacing is set by the widest weight matrix (the MLP's second layer), so a wider MLP makes every layer longer.
