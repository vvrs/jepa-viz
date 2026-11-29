"""Train the nano I-JEPA on CPU. `uv run train.py --help` lists the knobs; `export.py` ships the result."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import masks
from model import Config, Encoder, Predictor, take, target_embeddings

OUT = Path(__file__).parent / "out"


def augment(images: torch.Tensor, size: int, gen: torch.Generator) -> torch.Tensor:
    """Random crop and horizontal flip. images: uint8 [B, 3, S, S]."""
    B, _, S, _ = images.shape
    oy = torch.randint(0, S - size + 1, (B,), generator=gen)
    ox = torch.randint(0, S - size + 1, (B,), generator=gen)
    ar = torch.arange(size)
    cols = ox[:, None] + ar
    flip = torch.rand(B, generator=gen) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    rows = oy[:, None] + ar
    b = torch.arange(B)[:, None, None, None]
    c = torch.arange(3)[None, :, None, None]
    return images[b, c, rows[:, None, :, None], cols[:, None, None, :]]


def jepa_loss(encoder, target_encoder, predictor, img, ctx_idx, tgt_idx):
    """img [B,3,H,W]; ctx_idx [B,Nc]; tgt_idx [B,M,Nt]. Returns (loss, predictions, targets), the last two [B*M,Nt,C]."""
    B, M, Nt = tgt_idx.shape
    with torch.no_grad():
        h = target_embeddings(target_encoder, img)
    z = encoder(img, ctx_idx)
    flat_tgt = tgt_idx.reshape(B * M, Nt)
    pred = predictor(z.repeat_interleave(M, 0), ctx_idx.repeat_interleave(M, 0), flat_tgt)
    tgt = take(h.repeat_interleave(M, 0), flat_tgt)
    return F.smooth_l1_loss(pred, tgt), pred, tgt


@torch.no_grad()
def evaluate(encoder, target_encoder, predictor, images_u8, cfg: Config, seed: int = 0) -> dict:
    """Held-out loss, and how close predictions land to the right target versus a wrong one."""
    rng = np.random.default_rng(seed)
    losses, cos_right, cos_other_image, cos_other_patch, cos_mean = [], [], [], [], []
    spread = []
    for i in range(0, len(images_u8), 500):
        img = data.normalize(data.center(images_u8[i : i + 500], cfg.image_size))
        ctx, tgt = masks.sample_batch(rng, len(img), cfg.grid)
        loss, pred, h = jepa_loss(encoder, target_encoder, predictor, img, torch.from_numpy(ctx), torch.from_numpy(tgt))
        losses.append(loss.item())
        cos_right.append(F.cosine_similarity(pred, h, dim=-1).mean().item())
        # the same patch position in a different image: what you get from position alone
        cos_other_image.append(F.cosine_similarity(pred, h.roll(masks.NUM_TARGETS, 0), dim=-1).mean().item())
        # a different patch of the same image's target block
        cos_other_patch.append(F.cosine_similarity(pred, h.roll(h.shape[1] // 2, 1), dim=-1).mean().item())
        # the block's own average target: what you get from predicting one blur for the whole block
        cos_mean.append(F.cosine_similarity(h.mean(1, keepdim=True).expand_as(h), h, dim=-1).mean().item())
        spread.append(target_embeddings(target_encoder, img).std(dim=(0, 1)).mean().item())
    return {
        "loss": float(np.mean(losses)),
        "cos_prediction_vs_target": float(np.mean(cos_right)),
        "cos_prediction_vs_same_position_other_image": float(np.mean(cos_other_image)),
        "cos_prediction_vs_other_patch_same_block": float(np.mean(cos_other_patch)),
        "cos_block_mean_vs_target": float(np.mean(cos_mean)),
        "target_feature_std": float(np.mean(spread)),
    }


@torch.no_grad()
def features(encoder, images_u8, cfg: Config) -> torch.Tensor:
    out = []
    for i in range(0, len(images_u8), 1000):
        out.append(encoder(data.normalize(data.center(images_u8[i : i + 1000], cfg.image_size))).mean(1))
    return torch.cat(out)


def fit_probe(encoder, train, val, cfg: Config) -> tuple[torch.nn.Linear, torch.Tensor, torch.Tensor, float]:
    """Fit a linear classifier on frozen, average-pooled encoder features.

    Returns (head, mean, std, top-1 accuracy on val). The head expects features standardised with mean and std.
    """
    (xtr, ytr), (xva, yva) = train, val
    ftr, fva = features(encoder, xtr, cfg), features(encoder, xva, cfg)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
    torch.manual_seed(0)
    head = torch.nn.Linear(ftr.shape[1], int(ytr.max()) + 1)
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(head(ftr), ytr) + 1e-4 * head.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return head, mu, sd, (head(fva).argmax(1) == yva).float().mean().item()


def linear_probe(encoder, train, val, cfg: Config) -> float:
    """Top-1 accuracy of a linear classifier on frozen, average-pooled encoder features."""
    return fit_probe(encoder, train, val, cfg)[3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=0.08, help="fraction of steps spent warming up")
    p.add_argument("--ema", type=float, nargs=2, default=(0.99, 1.0), help="target-encoder momentum, start and end")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="0 leaves torch's default")
    p.add_argument("--name", default="nano", help="checkpoint goes to out/<name>.pt")
    for field, default in Config().to_dict().items():
        p.add_argument(f"--{field.replace('_', '-')}", type=int, default=default)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = Config(**{k: getattr(args, k) for k in Config().to_dict()})

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_x, train_y = data.load("train")
    val_x, val_y = data.load("val")
    print(f"train {tuple(train_x.shape)}  val {tuple(val_x.shape)}  config {cfg.to_dict()}")

    encoder, predictor = Encoder(cfg), Predictor(cfg)
    probe_random = linear_probe(encoder, (train_x, train_y), (val_x, val_y), cfg)
    print(f"linear probe, untrained encoder: {probe_random:.3f}")
    target_encoder = copy.deepcopy(encoder).requires_grad_(False)
    params = list(encoder.parameters()) + list(predictor.parameters())
    n_params = sum(p.numel() for p in params)
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    steps_per_epoch = len(train_x) // args.batch
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup))
    print(f"{n_params} trainable parameters, {total} steps")

    step, t0, history = 0, time.time(), []
    for epoch in range(args.epochs):
        perm = torch.randperm(len(train_x), generator=gen)
        running = 0.0
        for i in range(steps_per_epoch):
            lr = args.lr * (step + 1) / warm if step < warm else 1e-5 + (args.lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            for g in opt.param_groups:
                g["lr"] = lr
            img = data.normalize(augment(train_x[perm[i * args.batch : (i + 1) * args.batch]], cfg.image_size, gen))
            ctx, tgt = masks.sample_batch(rng, len(img), cfg.grid)
            loss, _, _ = jepa_loss(encoder, target_encoder, predictor, img, torch.from_numpy(ctx), torch.from_numpy(tgt))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            m = args.ema[0] + (args.ema[1] - args.ema[0]) * step / total
            with torch.no_grad():
                for q, k in zip(encoder.parameters(), target_encoder.parameters()):
                    k.mul_(m).add_(q.detach(), alpha=1 - m)
            running += loss.item()
            step += 1
        row = {"epoch": epoch + 1, "train_loss": running / steps_per_epoch, "minutes": (time.time() - t0) / 60}
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            row.update(evaluate(encoder, target_encoder, predictor, val_x[:1000], cfg))
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)

    metrics = evaluate(encoder, target_encoder, predictor, val_x, cfg)
    metrics["linear_probe_top1"] = linear_probe(target_encoder, (train_x, train_y), (val_x, val_y), cfg)
    metrics["linear_probe_top1_untrained"] = probe_random
    metrics["train_minutes"] = (time.time() - t0) / 60
    metrics["trainable_parameters"] = n_params
    print("final", json.dumps(metrics, indent=2))

    OUT.mkdir(exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "encoder": encoder.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "metrics": metrics,
            "history": history,
            "args": vars(args),
        },
        OUT / f"{args.name}.pt",
    )
    print(f"wrote {OUT / f'{args.name}.pt'}")


if __name__ == "__main__":
    main()
