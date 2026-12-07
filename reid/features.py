"""Features per passage: crop every frame with one of the four crop rules (reid/crops.py), embed each crop,
average over the passage and L2-normalise. Two methods without training:

  M0  colour histogram in HSV (8 x 4 x 4 bins), square-rooted: the lower bound
  M1  DINOv2 ViT-S/14 (facebook/dinov2-small), CLS token of a letterboxed 224 x 224 crop
"""

import numpy as np
from PIL import Image

from reid.crops import crop_boxes


def passage_crops(passage, crop):
    """PIL crops of one passage for crop type A, B, C or D (A and B: every visible shoe)."""
    out = []
    for f in passage["frames"]:
        if not f["boxes"]:
            continue
        img = Image.open(f["image"]).convert("RGB")
        cb = crop_boxes(f["boxes"], img.width, img.height)
        boxes = cb[crop] if crop in ("A", "B") else [cb[crop]]
        out += [img.crop(b) for b in boxes if b[2] - b[0] >= 4 and b[3] - b[1] >= 4]
    return out


def hsv_hist(img):
    hsv = np.asarray(img.convert("HSV"), dtype=np.int32)
    h, s, v = hsv[..., 0] * 8 // 256, hsv[..., 1] * 4 // 256, hsv[..., 2] * 4 // 256
    hist = np.bincount((h * 16 + s * 4 + v).ravel(), minlength=128).astype(np.float32)
    return np.sqrt(hist / max(hist.sum(), 1))


def letterbox(img, size=224):
    scale = size / max(img.size)
    im = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))   # ImageNet mean, so padding is "neutral"
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


class Dinov2:
    def __init__(self, name="facebook/dinov2-small", device=None, weights=None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        if weights:   # fine-tuned state dict (M3)
            self.model.load_state_dict(torch.load(weights, map_location=self.device))
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, crops, batch=64):
        torch = self.torch
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops), batch):
                x = torch.stack([torch.from_numpy(np.asarray(letterbox(c), dtype=np.float32) / 255).permute(2, 0, 1)
                                 for c in crops[i:i + batch]])
                x = ((x - self.mean) / self.std).to(self.device)
                feats.append(self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
        return np.concatenate(feats) if feats else np.zeros((0, 384), np.float32)


def passage_features(passages, crop, method, embedder=None):
    """One L2-normalised vector per passage (rows), and a mask of passages that had at least one crop."""
    vecs, ok = [], []
    for p in passages:
        crops = passage_crops(p, crop)
        if not crops:
            vecs.append(None)
            ok.append(False)
            continue
        f = np.stack([hsv_hist(c) for c in crops]) if method == "m0" else embedder(crops)
        v = f.mean(0)
        vecs.append(v / max(np.linalg.norm(v), 1e-8))
        ok.append(True)
    dim = next(v.shape[0] for v in vecs if v is not None)
    return np.stack([v if v is not None else np.zeros(dim, np.float32) for v in vecs]), np.array(ok)
