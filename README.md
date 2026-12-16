# Sole Searching — code

Code of the BSc thesis *Sole Searching: Synthetic Blender Data for Object Detection and Re-identification from a
Low Camera Viewpoint* (Hylke Wierda, BSc Artificial Intelligence, University of Amsterdam, December 2026).

The repository contains the Blender generator of the renders, the training and evaluation of the shoe detector
(YOLO26n), the baselines (Flying Shoes, Open Images, Objectron) and the re-identification models. The supplementary
tables of the thesis are in [sole-searching-supplement](https://github.com/Hylkewierda/sole-searching-supplement).

## Tags

| Tag | State |
|---|---|
| `generator-final` | the final generator (the *Final Pilot*, `configs/v1_pilot9.yaml`), as used for every render of the thesis |
| `thesis` | the code at the end of the thesis, with the run scripts of all experiments |

Render the Final Pilot from `generator-final`: later commits add 13 dog models that `v1_pilot9.yaml` does not
exclude, and the distractor loader uses every model folder it finds, so a render from a later commit with those
models on disk gives different scenes.

## Layout

| Folder | Contents |
|---|---|
| `generator/` | Blender scenes (BlenderProc): `scene_v1.py` detection images, `scene_pairs.py` re-identification passages, `scene_walk.py` walking sequences, `render_cutouts.py` shoes for Flying Shoes, `fetch_*.py` asset downloads |
| `configs/` | one YAML file per generator version; every randomisation factor is a switch. `v1_pilot*.yaml` are the pilots, `ablation/p9_*.yaml` the variants of sub-question 1b (and `p9_crowd_visor*.yaml` the renders with the privacy visor), `reid_*.yaml` the rendered passages |
| `assets/` | asset list with source and licence (`assets.csv`); the asset files themselves are downloaded, not committed |
| `train/` | assembly of training sets and YOLO26n training with checkpoint selection on real validation days |
| `eval/` | mAP50 per test set, two-level bootstrap (seeds and test frames), curves |
| `baselines/` | Open Images, Objectron and OWLv2 labels |
| `reid/` | crops, features, fine-tuning, real passages, matching tool and scoring |
| `runs/` | one shell script per experiment |
| `scripts/` | audits of renders and labels (contact sheets of every box and visible-pixel mask), replay checks |
| `labeling/` | Label Studio configuration for the real frames |
| `tests/` | unit tests of `reid/` |

### Run scripts per sub-question

The scripts use the working names of the experiments; the final round (November 2026) is behind every table of
the thesis.

| Thesis | Scripts |
|---|---|
| Generator pilots | `runs/v2_pilots.sh` |
| Sub-question 1a: one training source at a time | `runs/v2_dv1.sh`, `runs/v2_dv1_eval.sh` |
| Sub-question 1b: randomisation factors | `runs/v2_dv2*.sh` (render, train, control, eval) |
| Sub-question 2a: renders together with a few real labels | `runs/v2_dv3b.sh`, `runs/v2_dv3b_eval.sh` |
| Sub-question 2b: the share of renders at a fixed size | `runs/v2_dv3a.sh`, `runs/v2_dv3a_eval.sh` |
| Sub-question 3: re-identification on renders | `runs/render_reid_v*.sh`, `runs/reid_v1_methods.sh`, `runs/reid_v2_methods.sh` |
| Sub-question 3: re-identification at the store | `runs/reid_store.sh`, `runs/reid_real_pairs.sh` |
| Lower-body boxes with the privacy visor (Appendix D.4) | `runs/visor_render.sh`, `runs/v2_person_curve.sh`, `runs/run_mix20k.sh`, `train/build_person_sets.py`, `eval/person_eval.py` |
| Side results (appendix) | `runs/final_p9_scaling*.sh`, `runs/reid_sites_*.sh`, `runs/reid_v3_*.sh`, `runs/objectron_*.sh` |

## Setup

Pinned versions: BlenderProc 2.8.0, Blender 4.2.1 (downloaded by BlenderProc into `./blender`), Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python blenderproc==2.8.0
.venv/bin/blenderproc quickstart --blender-install-path ./blender   # downloads Blender 4.2.1
.venv/bin/blenderproc pip install pyyaml --blender-install-path ./blender
```

Large files (assets, renders, datasets, models, logs, caches) live under one folder, `DATA_ROOT`: set it in `.env`
(see `.env.example`) and run `source env.sh` before working on the project. Download the assets once:

```bash
python3 generator/fetch_polyhaven.py                  # CC0 floors, fabrics, HDRIs
python3 generator/fetch_gso_shoes.py                  # Google Scanned Objects shoes (CC-BY 4.0)
python3 generator/fetch_distractors.py                # distractor models
python3 generator/fetch_distractors.py --footwear     # open footwear models
```

Render the Final Pilot:

```bash
.venv/bin/blenderproc run generator/scene_v1.py configs/v1_pilot9.yaml output/p9 --num-scenes 2000 \
    --blender-install-path ./blender
```

This writes `images/` (jpg), `labels/` (YOLO, the visible part of each shoe), `meta/` (every sampled factor and,
per shoe, occlusion, truncation, view and stance) and `dataset.yaml`. Scenes are seeded by (seed, scene index), so a
large set can be rendered in parts with `--first-scene`. Each scene gives two camera poses.

## What is not included

- **Real camera frames and their labels.** They were recorded in public and semi-public places and are not
  published, for the privacy of the people recorded. The scripts that sample and label these frames are not part
  of this repository; the evaluation scripts expect the labelled test sets under a folder given by `LABELING`.
- **Assets.** Shoe, distractor, floor and HDRI files are downloaded by the `fetch_*.py` scripts. Every asset is
  listed in `assets/assets.csv` with its source and licence (CC0 or CC-BY 4.0); CC-BY assets need attribution
  when renders are shared.
- **Renders and trained weights.**

## Licence

The code is released under the MIT licence (`LICENSE`). Assets keep their own licences (`assets/assets.csv`).
