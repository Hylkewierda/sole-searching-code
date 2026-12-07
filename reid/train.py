"""M3: fine-tune DINOv2 ViT-S/14 on rendered passages (generator/scene_pairs.py, train split) so that crops of
the same identity, at either camera, lie close together.

Light fine-tuning: the last `--blocks` transformer blocks and the final norm train, the rest stays frozen.
Batches are P identities x K crops (the K crops drawn from that identity's passages at both cameras), with
the batch-hard triplet loss on the L2-normalised CLS token (Hermans et al. 2017). Augmentation keeps the
colour (it is identity information): small random crop and scale, horizontal flip, mild brightness.
A fixed number of epochs and no model selection, so no test data steers training.

    python -m reid.train <renders>/reid_v1_train --crop D --seed 0 --out <models>/reid_m3_D_s0

Real pairs (E3): the first n hand-matched pairs of a store run (shuffled with
the seed), optionally starting from M3, for a fixed number of updates:

    python -m reid.train --real-pairs <store>/2026-11-05/run --n-pairs 40 --init <models>/reid_v1/m3_D_s0/model.pt \
        --updates 150 --crop D --seed 0 --out <models>/reid_e3/mix_D_n40_s0
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from transformers import AutoModel

from reid.crops import crop_boxes
from reid.data import first_sites, load_renders
from reid.features import letterbox

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def crop_items(passages, crop):
    """(identity uid, image path, box) for every crop of every frame."""
    items = []
    for p in passages:
        for f in p["frames"]:
            if not f["boxes"]:
                continue
            w, h = Image.open(f["image"]).size
            cb = crop_boxes(f["boxes"], w, h)
            for b in (cb[crop] if crop in ("A", "B") else [cb[crop]]):
                if b[2] - b[0] >= 4 and b[3] - b[1] >= 4:
                    items.append((p["uid"], f["image"], b))
    return items


def real_pairs(run, n, seed):
    """Pairs of a hand-matched store run (matches.json, label 'match'), shuffled with the seed, first n. For one seed
    a smaller n is a subset of a larger one."""
    labels = json.loads((run / "matches.json").read_text())
    ids = sorted(q for q, v in labels.items() if v["label"] == "match")
    if n > len(ids):
        raise SystemExit(f"{n} pairs asked, only {len(ids)} in {run}")
    return [(str(q), labels[q]["match"]) for q in np.random.default_rng(seed).permutation(ids)[:n]]


def real_items(run, pairs, crop):
    """(identity, image path, box) for every stored crop of an exit passage and of its matched entrance passages.
    Stored crops are already cut out, so the box is the whole image."""
    passages = {p["id"]: p for p in json.loads((run / "passages.json").read_text())}
    items = []
    for q, match in pairs:
        for pid in [q, *match]:
            for rel in passages[pid]["crops"].get(crop, []):
                path = run / "crops" / rel
                w, h = Image.open(path).size
                if w >= 4 and h >= 4:
                    items.append((q, str(path), (0, 0, w, h)))
    return items


def augment(img, rng):
    w, h = img.size
    s = rng.uniform(0.85, 1.0)
    cw, ch = max(4, int(w * s)), max(4, int(h * s))
    x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))


def to_tensor(img):
    return (torch.from_numpy(np.asarray(letterbox(img), dtype=np.float32) / 255).permute(2, 0, 1) - MEAN) / STD


def batch_hard(emb, labels, margin):
    d = torch.cdist(emb, emb)
    same = labels[:, None] == labels[None, :]
    hardest_pos = (d * same.float()).max(1).values
    hardest_neg = (d + same.float() * 1e4).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renders", type=Path, nargs="?", help="rendered passages (or use --real-pairs)")
    ap.add_argument("--real-pairs", type=Path, help="store run dir with matches.json: train on real pairs instead")
    ap.add_argument("--n-pairs", type=int, help="with --real-pairs: how many pairs (shuffled with --seed)")
    ap.add_argument("--init", type=Path, help="start from this fine-tuned state dict (e.g. M3 on renders)")
    ap.add_argument("--updates", type=int, help="train exactly this many updates instead of --epochs")
    ap.add_argument("--crop", choices=["A", "B", "C", "D"], required=True)
    ap.add_argument("--sites", type=int, help="only the first N sites (learning curve)")
    ap.add_argument("--skip-sites", type=int, default=0, help="with --sites: start after the first N sites")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=4, help="last transformer blocks that train")
    ap.add_argument("--p", type=int, default=16, help="identities per batch")
    ap.add_argument("--k", type=int, default=4, help="crops per identity per batch")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    if (args.renders is None) == (args.real_pairs is None):
        ap.error("give either renders or --real-pairs")
    if args.real_pairs:
        if args.n_pairs is None:
            ap.error("--real-pairs needs --n-pairs")
        items = real_items(args.real_pairs, real_pairs(args.real_pairs, args.n_pairs, args.seed), args.crop)
    else:
        items = crop_items(first_sites(load_renders(args.renders), args.sites, args.skip_sites), args.crop)
    by_uid = {}
    for i, (uid, _, _) in enumerate(items):
        by_uid.setdefault(uid, []).append(i)
    uids = sorted(by_uid)
    print(f"{len(items)} crops of {len(uids)} identities, crop {args.crop}, device {device}", flush=True)

    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    for prm in model.parameters():
        prm.requires_grad = False
    train_params = []
    for blk in model.encoder.layer[-args.blocks:]:
        train_params += list(blk.parameters())
    train_params += list(model.layernorm.parameters())
    for prm in train_params:
        prm.requires_grad = True
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.05)
    steps_per_epoch = max(1, len(uids) // args.p)
    total = args.updates or args.epochs * steps_per_epoch
    epochs = -(-total // steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)

    log = []
    t0 = time.time()
    done = 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(uids)
        losses = []
        for st in range(min(steps_per_epoch, total - done)):
            done += 1
            batch_uids = order[st * args.p:(st + 1) * args.p]
            xs, ys = [], []
            for li, u in enumerate(batch_uids):
                for i in rng.choice(by_uid[u], args.k, replace=len(by_uid[u]) < args.k):
                    _, path, box = items[i]
                    xs.append(to_tensor(augment(Image.open(path).convert("RGB").crop(box), rng)))
                    ys.append(li)
            x = torch.stack(xs).to(device)
            emb = F.normalize(model(pixel_values=x).last_hidden_state[:, 0], dim=1)
            loss = batch_hard(emb, torch.tensor(ys, device=device), args.margin)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        log.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "time_s": round(time.time() - t0)})
        print(f"epoch {ep + 1}/{epochs} loss {log[-1]['loss']:.4f} ({log[-1]['time_s']} s)", flush=True)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "train_info.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                          "crops": len(items), "identities": len(uids), "updates": done,
                                                          "log": log}, indent=1))


if __name__ == "__main__":
    main()
