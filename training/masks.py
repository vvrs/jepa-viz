"""Multi-block masking, after `src/masks/multiblock.py` in facebookresearch/ijepa.

Two deliberate differences, both because an 8x8 grid is far smaller than the paper's 14x14 or 16x16:
the official sampler never lets a block touch the bottom row or right column (`randint(0, H - h)`),
and it shrinks any block as tall as the grid. On 8x8 that would hide a quarter of the image for good,
so blocks here may sit anywhere and the context block may be the whole grid.

`src/model/masking.ts` implements the same rule for the browser.
"""

import math

import numpy as np

NUM_TARGETS = 4
TARGET_SCALE = (0.15, 0.2)
TARGET_ASPECT = (0.75, 1.5)
CONTEXT_SCALE = (0.85, 1.0)
MIN_CONTEXT = 10


def block_size(rng: np.random.Generator, grid: int, scale: tuple[float, float], aspect: tuple[float, float]) -> tuple[int, int]:
    r = rng.random()  # the official code reuses one draw for scale and aspect ratio
    area = int(grid * grid * (scale[0] + r * (scale[1] - scale[0])))
    ar = aspect[0] + r * (aspect[1] - aspect[0])
    h = min(grid, max(1, round(math.sqrt(area * ar))))
    w = min(grid, max(1, round(math.sqrt(area / ar))))
    return h, w


def place(rng: np.random.Generator, grid: int, h: int, w: int) -> np.ndarray:
    top = rng.integers(0, grid - h + 1)
    left = rng.integers(0, grid - w + 1)
    m = np.zeros((grid, grid), dtype=bool)
    m[top : top + h, left : left + w] = True
    return m


def sample_one(rng: np.random.Generator, grid: int, t_size: tuple[int, int], c_size: tuple[int, int]):
    """One image's masks: a list of target blocks and the context that avoids all of them."""
    while True:
        targets = [place(rng, grid, *t_size) for _ in range(NUM_TARGETS)]
        context = place(rng, grid, *c_size)
        for t in targets:
            context &= ~t
        if context.sum() >= MIN_CONTEXT:
            return [np.flatnonzero(t) for t in targets], np.flatnonzero(context)


def sample_batch(rng: np.random.Generator, batch: int, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (context [B, Nc], targets [B, NUM_TARGETS, Nt]) as patch indices.

    Block sizes are shared across the batch. Context lists are cut to the shortest one so they stack,
    as the official collator does.
    """
    t_size = block_size(rng, grid, TARGET_SCALE, TARGET_ASPECT)
    c_size = block_size(rng, grid, CONTEXT_SCALE, (1.0, 1.0))
    samples = [sample_one(rng, grid, t_size, c_size) for _ in range(batch)]
    n_ctx = min(len(c) for _, c in samples)
    context = np.stack([c[:n_ctx] for _, c in samples])
    targets = np.stack([np.stack(t) for t, _ in samples])
    return context, targets
