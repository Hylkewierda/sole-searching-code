# Real data: labeling and failure analysis

From phone photos to a list of the situations in which detectors miss shoes.

## 1. Put the images in place

```
data/real/<location>/<YYYYMMDD>/IMG_1234.jpg
```

Location and day come from the folders, so file names do not matter and splits can be
made per location and day. `data/` is not committed.

Photos must be JPG or PNG. On an iPhone, set Settings → Camera → Formats → Most Compatible
before recording, or export as JPG (HEIC is not read).

Keep the dev locations (used for failure analysis) separate from the test locations.
Never look at test-set errors while designing synthetic data.

## 2. Pre-annotate with OWLv2

```bash
baselines/.venv/bin/python baselines/predict_owlv2.py --images data/real --out baselines/runs/owlv2/real
baselines/.venv/bin/python labeling/make_tasks.py --images data/real \
    --predictions baselines/runs/owlv2/real/predictions.json --out data/tasks/real.json
```

## 3. Label in Label Studio

One-time setup:

```bash
uv venv --python 3.11 labeling/.venv
uv pip install --python labeling/.venv/bin/python -r labeling/requirements.txt
```

```bash
labeling/start_labelstudio.sh      # http://localhost:8081
```

1. Create a project, then Settings → Labeling Interface → Code: paste `labeling/label_config.xml`.
2. Settings → Cloud Storage → Add Source Storage → Local files, absolute path
   `<repo>/data`, "Treat every bucket object as a source file" off.
3. Import `data/tasks/real.json`.

Per image: fix the OWLv2 boxes, then answer the image questions (indoor/outdoor, lighting,
floor). Per box: select it and set occlusion, view and blur only when they differ from the
default (no occlusion, view unknown, no blur). Use the label `ignore` for shoes that are too
small or ambiguous to count. Truncation and size are computed, not labeled.

Export: Export → JSON, save as for example `data/labels/dev_export.json`.

## 4. Evaluate

```bash
baselines/.venv/bin/python eval/evaluate.py --gt data/labels/dev_export.json --out eval/runs/dev_v1 \
    --pred owlv2=baselines/runs/owlv2/real/predictions.json \
    --pred oi_yolo26n=<path to>/oi_footwear_yolo26n_s0/weights/best.pt \
    --app
```

`report.md` lists per detector mAP50, mAP50-95, an operating point (best F1, or `--conf`),
false positives by type and the slices that lose the most shoes. `slices.csv` has recall with
95% Wilson intervals for every attribute value. `--app` opens FiftyOne with the errors tagged
(`op_<detector>` = tp/fp/fn) for browsing.

Matching is COCO-style at IoU 0.5. False positives are split into background (IoU < 0.1 with
every shoe), localization (0.1–0.5) and duplicate (a second box on an already found shoe).
Predictions mostly inside an `ignore` box are not counted. Size bins use the square root of
the relative box area: small < 0.10, medium < 0.25, large otherwise.

With about 150 dev images, slices with fewer than 10 shoes are not ranked and intervals
are wide. Treat the ranking as a guide for which factors to test, not as a result.
