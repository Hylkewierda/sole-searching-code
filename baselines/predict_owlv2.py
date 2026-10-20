"""Zero-shot shoe detection with OWLv2 on a folder of images.

Used twice: as an upper-bound baseline (no training on our data) and as
pre-annotation for Label Studio.

Outputs, per run directory:
  labels/<rel>.txt    YOLO format with confidence: "cls cx cy w h conf" (normalized),
                      mirroring the input folder structure
  predictions.json    per image: size + pixel boxes (x1, y1, x2, y2, score, prompt)
  run.json            model, prompts, thresholds, versions (for the journal)

Example:
  python predict_owlv2.py --images data/dev/images --out runs/owlv2/dev
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
os.environ.setdefault("HF_HOME", str(paths.CACHE / "huggingface"))   # model weights on the share, set before transformers loads

import torch
import torchvision
import transformers
from PIL import Image, ImageOps
from transformers import Owlv2ForObjectDetection, Owlv2Processor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_image(path: Path) -> Image.Image:
    # Phone photos carry their rotation in EXIF; labels must match the displayed orientation.
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


@torch.no_grad()
def detect(model, processor, image, prompts, threshold, nms_iou, device):
    inputs = processor(text=[prompts], images=image, return_tensors="pt").to(device)
    outputs = model(**inputs)
    # OWLv2 pads the image to a square (bottom/right) before resizing, so boxes are
    # relative to the padded square; scaling by the long side maps them back to pixels.
    w, h = image.size
    side = max(w, h)
    result = processor.post_process_grounded_object_detection(
        outputs, threshold=threshold, target_sizes=[(side, side)], text_labels=[prompts]
    )[0]
    boxes = result["boxes"].cpu()
    scores = result["scores"].cpu()
    labels = result["labels"].cpu()
    if len(boxes):
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        # All prompts describe the same class, so suppress duplicates across prompts.
        keep = torchvision.ops.nms(boxes, scores, nms_iou)
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return [
        {
            "x1": round(b[0], 1), "y1": round(b[1], 1), "x2": round(b[2], 1), "y2": round(b[3], 1),
            "score": round(s, 4), "prompt": prompts[l],
        }
        for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist())
    ]


def to_yolo_line(det, w, h, cls_id=0):
    cx = (det["x1"] + det["x2"]) / 2 / w
    cy = (det["y1"] + det["y2"]) / 2 / h
    bw = (det["x2"] - det["x1"]) / w
    bh = (det["y2"] - det["y1"]) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {det['score']:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder with images (searched recursively)")
    ap.add_argument("--out", required=True, type=Path, help="run directory to write to")
    ap.add_argument("--prompts", nargs="+", default=["a photo of a shoe"],
                    help="text queries, all mapped to class 0 (shoe)")
    ap.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="keep low so mAP can be computed; filter later for pre-annotation")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = ap.parse_args()

    images = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"no images found in {args.images}")

    device = pick_device(args.device)
    processor = Owlv2Processor.from_pretrained(args.model)
    model = Owlv2ForObjectDetection.from_pretrained(args.model).to(device).eval()

    label_dir = args.out / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    for i, path in enumerate(images, 1):
        image = load_image(path)
        w, h = image.size
        dets = detect(model, processor, image, args.prompts, args.threshold, args.nms_iou, device)
        rel = str(path.relative_to(args.images))
        predictions.append({"image": rel, "width": w, "height": h, "detections": dets})
        # Mirror the input folders: phone photos repeat names (IMG_0001.jpg) across days.
        label_path = (label_dir / rel).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("".join(to_yolo_line(d, w, h) + "\n" for d in dets))
        print(f"[{i}/{len(images)}] {rel}: {len(dets)} boxes (max score "
              f"{max((d['score'] for d in dets), default=0):.2f})")

    (args.out / "predictions.json").write_text(json.dumps(predictions, indent=1))
    (args.out / "run.json").write_text(json.dumps({
        "model": args.model, "prompts": args.prompts, "threshold": args.threshold,
        "nms_iou": args.nms_iou, "device": device, "num_images": len(images),
        "images_dir": str(args.images.resolve()),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
    }, indent=1))
    print(f"wrote {len(images)} label files to {label_dir}")


if __name__ == "__main__":
    main()
