"""Ship a checkpoint to the browser: weights, sample images, and a reference trace for the parity test.

    uv run export.py out/nano.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import masks
from model import IMAGE_MEAN, IMAGE_STD, LN_EPS, Config, Encoder, Predictor, take, target_embeddings
from train import fit_probe

REPO = Path(__file__).parent.parent
PUBLIC = REPO / "public" / "model"
FIXTURE = REPO / "tests" / "fixtures"
SAMPLES_PER_CLASS = 3


def rename(prefix: str, key: str) -> str:
    """state_dict key -> the name `src/model/weights.ts` asks for."""
    key = key.replace("blocks.", "L").replace("norm1.", "ln1.").replace("norm2.", "ln2.").replace("attn.", "")
    key = key.replace("patch_embed.", "patch.")
    if key.endswith(".weight"):
        key = key[: -len(".weight")] + (".g" if ".ln" in key or key.startswith("norm") else ".w")
    elif key.endswith(".bias"):
        key = key[: -len(".bias")] + ".b"
    return f"{prefix}.{key}"


class Blob:
    def __init__(self) -> None:
        self.index: dict[str, dict] = {}
        self.chunks: list[np.ndarray] = []
        self.offset = 0

    def add(self, name: str, t: torch.Tensor, shape: list[int] | None = None) -> None:
        a = t.detach().float().numpy().astype("<f4")
        shape = shape or list(a.shape)
        assert int(np.prod(shape)) == a.size, name
        self.index[name] = {"shape": shape, "offset": self.offset}
        self.chunks.append(a.reshape(-1))
        self.offset += a.size

    def write(self, path: Path) -> None:
        path.write_bytes(np.concatenate(self.chunks).tobytes())


def pick_samples(val_x: torch.Tensor, val_y: torch.Tensor, size: int) -> tuple[np.ndarray, list[str]]:
    gen = torch.Generator().manual_seed(7)
    names = list(data.CLASSES.values())
    images, labels = [], []
    for c in range(len(names)):
        idx = torch.nonzero(val_y == c).flatten()
        for i in idx[torch.randperm(len(idx), generator=gen)[:SAMPLES_PER_CLASS]]:
            images.append(data.center(val_x[i : i + 1], size)[0].permute(1, 2, 0).numpy())
            labels.append(names[c])
    order = np.random.default_rng(7).permutation(len(images))
    return np.stack(images)[order], [labels[i] for i in order]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False)
    cfg = Config(**ckpt["config"])
    encoder, target_encoder, predictor = Encoder(cfg), Encoder(cfg), Predictor(cfg)
    encoder.load_state_dict(ckpt["encoder"])
    target_encoder.load_state_dict(ckpt["target_encoder"])
    predictor.load_state_dict(ckpt["predictor"])

    blob = Blob()
    for prefix, net in (("context", encoder), ("target", target_encoder), ("predictor", predictor)):
        for key, t in net.state_dict().items():
            if key == "patch_embed.weight":
                blob.add(f"{prefix}.patch.w", t, [cfg.enc_dim, 3 * cfg.patch_size**2])
            elif key == "mask_token":
                blob.add(f"{prefix}.mask_token", t, [cfg.pred_dim])
            else:
                blob.add(rename(prefix, key), t)
        blob.add(f"{prefix}.pos", net.pos_embed)

    val_x, val_y = data.load("val")
    samples, labels = pick_samples(val_x, val_y, cfg.image_size)

    # The linear probe the Inference mode runs: fitted on the frozen target encoder, as the paper evaluates.
    # Standardisation is folded into the weights so the browser applies one linear map to the pooled features.
    head, mu, sd, probe_acc = fit_probe(target_encoder, data.load("train"), (val_x, val_y), cfg)
    with torch.no_grad():
        probe_w = head.weight / sd
        probe_b = head.bias - (head.weight * (mu / sd)).sum(1)
    blob.add("probe.w", probe_w)
    blob.add("probe.b", probe_b)
    print(f"linear probe top-1: {probe_acc:.4f} (checkpoint recorded {ckpt['metrics']['linear_probe_top1']:.4f})")

    PUBLIC.mkdir(parents=True, exist_ok=True)
    blob.write(PUBLIC / "nano-ijepa.bin")
    a = ckpt["args"]
    manifest = {
        "config": cfg.to_dict(),
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
        "ln_eps": LN_EPS,
        "classes": list(data.CLASSES.values()),
        "metrics": ckpt["metrics"],
        "training": {
            "dataset": "Imagenette (10 ImageNet classes), 9,469 training images at 64x64",
            "epochs": a["epochs"],
            "batch": a["batch"],
            "lr": a["lr"],
            "ema_start": a["ema"][0],
            "ema_end": a["ema"][1],
        },
        "tensors": blob.index,
    }
    (PUBLIC / "nano-ijepa.json").write_text(json.dumps(manifest))
    (PUBLIC / "samples.bin").write_bytes(samples.astype(np.uint8).tobytes())
    (PUBLIC / "samples.json").write_text(json.dumps({"size": cfg.image_size, "count": len(samples), "labels": labels}))

    # Reference trace: one image, one mask set, PyTorch's answers.
    ctx, tgt = masks.sample_batch(np.random.default_rng(3), 1, cfg.grid)
    img_u8 = torch.from_numpy(samples[0]).permute(2, 0, 1).unsqueeze(0)
    img = data.normalize(img_u8)
    ctx_t, tgt_t = torch.from_numpy(ctx), torch.from_numpy(tgt)
    flat = tgt_t.reshape(masks.NUM_TARGETS, -1)
    with torch.no_grad():
        h = target_embeddings(target_encoder, img)
        tgt_h = take(h.repeat_interleave(masks.NUM_TARGETS, 0), flat)
        logits = (target_encoder(img).mean(1) @ probe_w.T + probe_b)[0]
    # Gradients of the same loss, for the browser's backward pass to match.
    z = encoder(img, ctx_t)
    pred = predictor(z.repeat_interleave(masks.NUM_TARGETS, 0), ctx_t.repeat_interleave(masks.NUM_TARGETS, 0), flat)
    loss = F.smooth_l1_loss(pred, tgt_h)
    loss.backward()
    grad_norms, grads = {}, {}
    for prefix, net in (("context", encoder), ("predictor", predictor)):
        for key, param in net.named_parameters():
            name = f"{prefix}.patch.w" if key == "patch_embed.weight" else f"{prefix}.mask_token" if key == "mask_token" else rename(prefix, key)
            grad_norms[name] = param.grad.norm().item()
            if param.numel() <= 64 or name in ("context.patch.b", "predictor.proj.b"):
                grads[name] = param.grad.flatten().tolist()
    FIXTURE.mkdir(parents=True, exist_ok=True)
    (FIXTURE / "reference.json").write_text(
        json.dumps(
            {
                "sample": 0,
                "context": ctx[0].tolist(),
                "targets": tgt[0].tolist(),
                "context_out": z[0].flatten().tolist(),
                "target_normed": h[0].flatten().tolist(),
                "predicted": [b.flatten().tolist() for b in pred],
                "loss": loss.item(),
                "probe_logits": logits.tolist(),
                "grad_norms": grad_norms,
                "grads": grads,
            }
        )
    )
    size_kb = (PUBLIC / "nano-ijepa.bin").stat().st_size / 1024
    print(f"wrote {PUBLIC} ({size_kb:.0f} kB of weights, {len(samples)} samples) and {FIXTURE / 'reference.json'}")


if __name__ == "__main__":
    main()
