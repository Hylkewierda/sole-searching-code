# Baselines

Two detectors that need no low-viewpoint training data. They are evaluated on the real
dev split to find where existing approaches fail, before any synthetic data is made.

| Baseline | What it answers | Script |
|---|---|---|
| YOLO26n fine-tuned on Open Images footwear | How far does the largest existing (eye-level) shoe dataset get you? | `openimages_footwear.py`, run via `train_openimages_colab.ipynb` |
| OWLv2 zero-shot, prompt "a photo of a shoe" | How far does a large open-vocabulary model get without any training? Also used for pre-annotation. | `predict_owlv2.py` |

Open Images annotates the most specific class only, so `Footwear`, `Boot`, `High heels` and
`Sandal` are all mapped to one class `shoe`. Images with a group-of footwear box are dropped,
because the shoes inside such a box are not labeled individually.

## Setup (local)

```bash
uv venv --python 3.11 baselines/.venv
uv pip install --python baselines/.venv/bin/python -r baselines/requirements.txt
```

## OWLv2

```bash
baselines/.venv/bin/python baselines/predict_owlv2.py --images <image folder> --out baselines/runs/owlv2/<name>
```

Writes YOLO labels with a confidence column, `predictions.json` (pixel boxes) and `run.json`
(model, prompts, versions). The default threshold (0.05) is low on purpose so mAP can be
computed; filter higher (about 0.2) for pre-annotation. Runs on Apple Silicon (MPS), CUDA or CPU.

## Open Images baseline

Train on Colab: upload `train_openimages_colab.ipynb`, pick a GPU runtime, run all cells.
Weights and metrics are saved to `MyDrive/lowview-synth/runs/<name>/`.

The notebook embeds `openimages_footwear.py`. After editing the script, rebuild it:

```bash
baselines/.venv/bin/python baselines/build_notebook.py
```

Local smoke test (small, uses the Open Images validation split so the ~2 GB train
annotations are not downloaded):

```bash
baselines/.venv/bin/python baselines/openimages_footwear.py prepare --out /tmp/oi --cache /tmp/oi_cache \
    --max-train 40 --max-val 20 --train-split validation
baselines/.venv/bin/python baselines/openimages_footwear.py train --data /tmp/oi/dataset.yaml \
    --project /tmp/oi_runs --name smoke --epochs 1 --imgsz 320 --batch 8 --device cpu --workers 0
```
