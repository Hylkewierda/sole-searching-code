"""Evaluate shoe detectors on a labeled real split and find where they fail.

Ground truth is a Label Studio JSON export made with labeling/label_config.xml.
Predictions come from one or more detectors, each given as NAME=SOURCE where SOURCE is
  - a predictions.json from baselines/predict_owlv2.py (its run.json says which folder), or
  - YOLO weights (.pt), which are run here on the ground-truth images.

Per detector it reports:
  - mAP50 and mAP50-95 (FiftyOne, COCO-style, "ignore" boxes are crowd regions)
  - an operating point: the confidence threshold with the best F1 (or --conf)
  - recall at that point per slice: occlusion, view, blur, truncated, size (per box)
    and setting, lighting, floor, location (per image), with 95% Wilson intervals
  - false positives by type: background, localization, duplicate
  - the slices that lose the most detections, i.e. candidate failure modes

Outputs in --out: report.md, slices.csv, false_positives.csv, per-detector predictions
(for .pt sources) and a persistent FiftyOne dataset for browsing the errors (--app).

Example:
  python eval/evaluate.py --gt data/labels/dev_export.json --out eval/runs/dev_v1 \
      --pred owlv2=baselines/runs/owlv2/real/predictions.json \
      --pred oi_yolo26n=runs/oi_footwear_yolo26n_s0/weights/best.pt
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths
DOC_ROOT = paths.DATASETS   # Label Studio document root of the evaluation sets (--doc-root overrides)

IOU_MATCH = 0.5
IOU_LOCALIZATION = 0.1      # FP with IoU in [0.1, 0.5) to a real shoe = poorly placed box
IOA_IGNORE = 0.5            # FP mostly inside an "ignore" region is not counted
BORDER = 0.005              # box within 0.5% of the image edge = truncated
SIZE_BINS = [(0.10, "small"), (0.25, "medium"), (math.inf, "large")]  # sqrt(relative area)
MIN_SLICE = 10              # slices with fewer boxes are reported but not ranked
IGNORE_LABELS = {"ignore"}   # Label Studio labels scored as crowd regions (--ignore-label adds more)

BOX_ATTRS = ["occlusion", "view", "blur", "truncated", "size", "visibility", "recognisable", "countable"]
REGION_CHOICES = ("occlusion", "view", "blur", "visibility", "recognisable", "context")
MIN_COUNTABLE_PX = 20       # countable shoe: box at least this many pixels tall (label_config_countable.xml)
IMAGE_ATTRS = ["setting", "lighting", "floor", "location"]


# ---------------------------------------------------------------- ground truth

def is_countable(b, im):
    """Countable shoe (decided 14 Oct 2026, before looking at model results on it): at least half
    visible, recognisable as a shoe in this single frame, at least MIN_COUNTABLE_PX tall, not on a
    bicycle. Boxes without the countable annotation are 'unknown'."""
    if b["visibility"] == "unknown" or b["recognisable"] == "unknown":
        return "unknown"
    h_px = b["box"][3] * im.get("height", 480)
    ok = (b["visibility"] != "less than half" and b["recognisable"] != "streak only"
          and h_px >= MIN_COUNTABLE_PX and not b["on_bicycle"])
    return "yes" if ok else "no"


def size_bin(w, h):
    s = math.sqrt(w * h)
    return next(name for limit, name in SIZE_BINS if s < limit)


def load_ground_truth(export_path):
    """Label Studio JSON export -> list of images with relative [x, y, w, h] boxes."""
    tasks = json.loads(Path(export_path).read_text())
    images, skipped = [], 0
    for task in tasks:
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            skipped += 1
            continue
        result = anns[-1]["result"]
        url = task["data"]["image"]
        path = DOC_ROOT / url.split("?d=", 1)[1] if "?d=" in url else Path(url)

        per_region = defaultdict(dict)
        image_choices = {}
        for r in result:
            if r["type"] == "choices":
                choices = r["value"]["choices"]
                if r.get("from_name") in REGION_CHOICES and "id" in r:
                    per_region[r["id"]][r["from_name"]] = choices
                else:
                    image_choices[r["from_name"]] = choices

        boxes = []
        for r in result:
            if r["type"] != "rectanglelabels":
                continue
            v = r["value"]
            x, y, w, h = v["x"] / 100, v["y"] / 100, v["width"] / 100, v["height"] / 100
            attrs = per_region.get(r["id"], {})
            boxes.append({
                "box": [x, y, w, h],
                "ignore": v["rectanglelabels"][0] in IGNORE_LABELS,
                "occlusion": attrs.get("occlusion", ["none"])[0],
                "view": attrs.get("view", ["unknown"])[0],
                "blur": "motion blur" in attrs.get("blur", []),
                "visibility": attrs.get("visibility", ["unknown"])[0],
                "recognisable": attrs.get("recognisable", ["unknown"])[0],
                "on_bicycle": "on bicycle" in attrs.get("context", []),
                "truncated": x < BORDER or y < BORDER or x + w > 1 - BORDER or y + h > 1 - BORDER,
                "size": size_bin(w, h),
                "lswh": (r.get("original_width"), r.get("original_height")),
            })

        images.append({
            "path": path.resolve(),
            "location": task["data"].get("location", "unknown"),
            "date": task["data"].get("date", "unknown"),
            "setting": image_choices.get("setting", ["unknown"])[0],
            "lighting": image_choices.get("lighting", []) or ["normal"],
            "floor": image_choices.get("floor", ["unknown"])[0],
            "boxes": boxes,
        })
    if skipped:
        print(f"note: {skipped} tasks without a submitted annotation were skipped")
    if not images:
        sys.exit("no annotated images in the export")

    for im in images:
        with Image.open(im["path"]) as img:
            im["width"], im["height"] = ImageOps.exif_transpose(img).size
        for b in im["boxes"]:
            lw, lh = b.pop("lswh")
            if lw and (lw, lh) != (im["width"], im["height"]):
                print(f"warning: {im['path'].name}: Label Studio saw {lw}x{lh}, file is "
                      f"{im['width']}x{im['height']} (EXIF rotation?)")
            b["countable"] = is_countable(b, im)
    return images


# ---------------------------------------------------------------- predictions

def load_predictions(source, images, out_dir, name):
    """Returns {absolute image path: [(x1, y1, x2, y2, score) relative to image size]}."""
    source = Path(source)
    if source.suffix == ".pt":
        source = predict_yolo(source, images, out_dir / "preds" / name)
    run = json.loads((source.parent / "run.json").read_text())
    base = Path(run["images_dir"])
    preds = {}
    for p in json.loads(source.read_text()):
        w, h = p["width"], p["height"]
        preds[(base / p["image"]).resolve()] = [
            (d["x1"] / w, d["y1"] / h, d["x2"] / w, d["y2"] / h, d["score"]) for d in p["detections"]
            # zero-area boxes (seen from a weakly trained YOLO at conf 0.001) break FiftyOne's matching
            if d["x2"] > d["x1"] and d["y2"] > d["y1"]
        ]
    missing = [im["path"] for im in images if im["path"] not in preds]
    if missing:
        sys.exit(f"{name}: no predictions for {len(missing)} images, e.g. {missing[0]}")
    return preds


def predict_yolo(weights, images, out_dir):
    """Run YOLO weights on the GT images; writes the same format as predict_owlv2.py."""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    records = []
    for im in images:
        r = model.predict(str(im["path"]), conf=0.001, verbose=False)[0]
        h, w = r.orig_shape
        records.append({
            "image": str(im["path"].relative_to(DOC_ROOT)), "width": w, "height": h,
            "detections": [
                {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "score": s}
                for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
            ],
        })
    (out_dir / "predictions.json").write_text(json.dumps(records))
    (out_dir / "run.json").write_text(json.dumps({
        "model": str(Path(weights).resolve()), "conf": 0.001, "images_dir": str(DOC_ROOT),
    }, indent=1))
    return out_dir / "predictions.json"


# ---------------------------------------------------------------- matching

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ioa(pred, region):
    """Fraction of the prediction that lies inside the region."""
    ix = max(0.0, min(pred[2], region[2]) - max(pred[0], region[0]))
    iy = max(0.0, min(pred[3], region[3]) - max(pred[1], region[1]))
    area = (pred[2] - pred[0]) * (pred[3] - pred[1])
    return ix * iy / area if area > 0 else 0.0


def match_image(gt_boxes, preds):
    """Greedy COCO-style matching at IoU 0.5, highest score first.

    Because matching is greedy by score, the outcome of every prediction above a
    threshold t is the same as when only predictions >= t are matched, so the
    operating point can be swept afterwards without re-matching.
    Returns (gt_hit_score per GT box or None, per prediction (score, outcome)).
    """
    gts = [(b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]) for b in gt_boxes]
    real = [i for i, b in enumerate(gt_boxes) if not b["ignore"]]
    ignore = [i for i, b in enumerate(gt_boxes) if b["ignore"]]
    hit = [None] * len(gt_boxes)
    outcomes = []
    for p in sorted(preds, key=lambda p: -p[4]):
        box, score = p[:4], p[4]
        best, best_iou = None, IOU_MATCH
        for i in real:
            if hit[i] is None:
                v = iou(box, gts[i])
                if v >= best_iou:
                    best, best_iou = i, v
        if best is not None:
            hit[best] = score
            outcomes.append((score, "tp"))
            continue
        if any(ioa(box, gts[i]) >= IOA_IGNORE for i in ignore):
            outcomes.append((score, "ignored"))
            continue
        max_iou = max((iou(box, gts[i]) for i in real), default=0.0)
        if max_iou >= IOU_MATCH:
            outcomes.append((score, "fp_duplicate"))
        elif max_iou >= IOU_LOCALIZATION:
            outcomes.append((score, "fp_localization"))
        else:
            outcomes.append((score, "fp_background"))
    return hit, outcomes


def best_f1_threshold(images, matches, n_gt):
    scored = sorted(
        ((s, o) for m in matches.values() for s, o in m[1] if o != "ignored"), key=lambda x: -x[0]
    )
    best = (0.0, 0.5)
    tp = fp = 0
    for s, o in scored:
        if o == "tp":
            tp += 1
        else:
            fp += 1
        f1 = 2 * tp / (2 * tp + fp + (n_gt - tp)) if n_gt else 0.0
        if f1 > best[0]:
            best = (f1, s)
    return best[1]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - m), min(1.0, c + m))


# ---------------------------------------------------------------- FiftyOne

def build_dataset(images, all_preds, name):
    import fiftyone as fo

    fo.config.show_progress_bars = False
    if fo.dataset_exists(name):
        fo.delete_dataset(name)
    ds = fo.Dataset(name, persistent=True)
    samples = []
    for im in images:
        s = fo.Sample(filepath=str(im["path"]))
        for k in ("location", "date", "setting", "lighting", "floor"):
            s[k] = im[k]
        s["ground_truth"] = fo.Detections(detections=[
            fo.Detection(
                label="shoe", bounding_box=b["box"], iscrowd=int(b["ignore"]),
                **{k: b[k] for k in BOX_ATTRS},
            ) for b in im["boxes"]
        ])
        for model, preds in all_preds.items():
            s[model] = fo.Detections(detections=[
                fo.Detection(label="shoe", confidence=p[4],
                             bounding_box=[p[0], p[1], p[2] - p[0], p[3] - p[1]])
                for p in preds[im["path"]]
            ])
        samples.append(s)
    ds.add_samples(samples)
    return ds


def fiftyone_map(ds, model):
    common = dict(gt_field="ground_truth", compute_mAP=True, iscrowd="iscrowd", progress=False)
    m50 = ds.evaluate_detections(model, iou_threshs=[0.5], **common).mAP()
    m5095 = ds.evaluate_detections(model, **common).mAP()
    return m50, m5095


def tag_errors(ds, model, conf):
    """Store per-object outcomes at the operating point, for browsing in the App."""
    from fiftyone import ViewField as F

    view = ds.filter_labels(model, F("confidence") >= conf, only_matches=False)
    view.evaluate_detections(model, gt_field="ground_truth", eval_key=f"op_{model}",
                             iou=IOU_MATCH, iscrowd="iscrowd", progress=False)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path, help="Label Studio JSON export")
    ap.add_argument("--pred", required=True, action="append", metavar="NAME=SOURCE",
                    help="predictions.json or YOLO .pt; repeat for several detectors")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conf", type=float, help="fixed operating threshold (default: best F1 per detector)")
    ap.add_argument("--dataset-name", help="FiftyOne dataset name (default: lowview-eval-<out dir name>)")
    ap.add_argument("--no-fiftyone", action="store_true", help="skip mAP and the FiftyOne dataset")
    ap.add_argument("--app", action="store_true", help="open the FiftyOne App afterwards")
    ap.add_argument("--drop-dataset", action="store_true",
                    help="delete the FiftyOne dataset after the report is written (saves ~1 GB per set; "
                         "the report, slices and false positives stay; rerun without it to browse errors)")
    ap.add_argument("--ignore-label", action="append", default=[], metavar="LABEL",
                    help="also score boxes with this label as ignore regions, e.g. foot "
                         "(default: only 'ignore'; other labels count as objects)")
    ap.add_argument("--countable", action="store_true",
                    help="score only countable shoes; the others become ignore regions")
    ap.add_argument("--doc-root", type=Path,
                    help="Label Studio document root (default: data/ in this repo)")
    args = ap.parse_args()
    global DOC_ROOT
    if args.doc_root:
        DOC_ROOT = args.doc_root.resolve()
    IGNORE_LABELS.update(args.ignore_label)

    args.out.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth(args.gt)
    if args.countable:
        for im in images:
            for b in im["boxes"]:
                if not b["ignore"] and b["countable"] == "unknown":
                    sys.exit(f"--countable: {im['path'].name} has boxes without visibility/recognisable")
                if b["countable"] == "no":
                    b["ignore"] = True
    n_gt = sum(not b["ignore"] for im in images for b in im["boxes"])
    print(f"{len(images)} images, {n_gt} shoes, "
          f"{sum(b['ignore'] for im in images for b in im['boxes'])} ignore regions")

    all_preds = {}
    for spec in args.pred:
        name, _, source = spec.partition("=")
        if not source:
            sys.exit(f"--pred needs NAME=SOURCE, got {spec}")
        all_preds[name] = load_predictions(source, images, args.out, name)

    ds = None
    if not args.no_fiftyone:
        ds = build_dataset(images, all_preds, args.dataset_name or f"lowview-eval-{args.out.name}")

    slice_rows, fp_rows, summary = [], [], []
    report = [f"# Evaluation: {args.gt.name}", "",
              f"{len(images)} images, {n_gt} shoes, locations: "
              f"{', '.join(sorted({im['location'] for im in images}))}", ""]

    for model, preds in all_preds.items():
        matches = {im["path"]: match_image(im["boxes"], preds[im["path"]]) for im in images}
        conf = args.conf if args.conf is not None else best_f1_threshold(images, matches, n_gt)

        # recall per slice at the operating point
        slices = defaultdict(lambda: [0, 0])      # (attribute, value) -> [found, total]
        fps = defaultdict(int)
        fp_by_image_attr = defaultdict(int)
        tp_total = 0
        for im in images:
            hit, outcomes = matches[im["path"]]
            for b, h in zip(im["boxes"], hit):
                if b["ignore"]:
                    continue
                found = h is not None and h >= conf
                tp_total += found
                keys = [("all", "all")] + [(a, str(b[a])) for a in BOX_ATTRS]
                keys += [(a, v) for a in IMAGE_ATTRS
                         for v in (im[a] if isinstance(im[a], list) else [im[a]])]
                for key in keys:
                    slices[key][0] += found
                    slices[key][1] += 1
            for s, o in outcomes:
                if s >= conf and o.startswith("fp_"):
                    fps[o] += 1
                    for a in IMAGE_ATTRS:
                        for v in (im[a] if isinstance(im[a], list) else [im[a]]):
                            fp_by_image_attr[(a, v)] += 1

        n_fp = sum(fps.values())
        precision = tp_total / (tp_total + n_fp) if tp_total + n_fp else float("nan")
        recall = tp_total / n_gt if n_gt else float("nan")
        m50, m5095 = fiftyone_map(ds, model) if ds is not None else (float("nan"),) * 2
        if ds is not None:
            tag_errors(ds, model, conf)
        summary.append((model, m50, m5095, conf, precision, recall, n_fp))

        for (attr, value), (k, n) in sorted(slices.items()):
            lo, hi = wilson(k, n)
            slice_rows.append({
                "model": model, "attribute": attr, "value": value, "shoes": n, "found": k,
                "recall": round(k / n, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                "missed": n - k,
                "fp_in_images": fp_by_image_attr.get((attr, value), "") if attr in IMAGE_ATTRS else "",
            })
        for t in ("fp_background", "fp_localization", "fp_duplicate"):
            fp_rows.append({"model": model, "type": t[3:], "count": fps.get(t, 0)})

        # failure modes: slices that are clearly worse than overall, ranked by missed shoes
        # beyond what the overall recall predicts
        worst = []
        for (attr, value), (k, n) in slices.items():
            if attr == "all" or n < MIN_SLICE:
                continue
            excess = (recall - k / n) * n
            if excess > 0:
                worst.append((excess, attr, value, k, n))
        worst.sort(reverse=True)

        report += [f"## {model}", "",
                   f"mAP50 {m50:.3f}, mAP50-95 {m5095:.3f}. Operating point conf >= {conf:.3f}: "
                   f"precision {precision:.3f}, recall {recall:.3f}, {n_fp} false positives "
                   f"({', '.join(f'{fps.get(t, 0)} {t[3:]}' for t in ('fp_background', 'fp_localization', 'fp_duplicate'))}).",
                   "", "Candidate failure modes (slices with at least "
                   f"{MIN_SLICE} shoes, ranked by shoes missed beyond the overall recall):", "",
                   "| slice | shoes | recall | 95% CI | extra misses |", "|---|---|---|---|---|"]
        for excess, attr, value, k, n in worst[:8]:
            lo, hi = wilson(k, n)
            report.append(f"| {attr} = {value} | {n} | {k / n:.2f} | {lo:.2f}–{hi:.2f} | {excess:.1f} |")
        if not worst:
            report.append("| (none) | | | | |")
        report.append("")

    report[4:4] = ["| detector | mAP50 | mAP50-95 | conf | precision | recall | FP |",
                   "|---|---|---|---|---|---|---|"] + [
        f"| {m} | {a:.3f} | {b:.3f} | {c:.3f} | {p:.3f} | {r:.3f} | {f} |"
        for m, a, b, c, p, r, f in summary] + [""]

    (args.out / "report.md").write_text("\n".join(report) + "\n")
    for fname, rows in (("slices.csv", slice_rows), ("false_positives.csv", fp_rows)):
        with open(args.out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (args.out / "run.json").write_text(json.dumps({
        "gt": str(args.gt.resolve()), "pred": args.pred, "conf": args.conf,
        "iou_match": IOU_MATCH, "size_bins": [b[0] for b in SIZE_BINS[:-1]],
        "fiftyone_dataset": ds.name if ds is not None else None,
    }, indent=1))
    print("\n".join(report))
    print(f"written to {args.out}")

    if args.app and ds is not None:
        import fiftyone as fo
        session = fo.launch_app(ds)
        session.wait()
    elif args.drop_dataset and ds is not None:
        ds.delete()
        print(f"FiftyOne dataset {ds.name} deleted (--drop-dataset)")


if __name__ == "__main__":
    main()
