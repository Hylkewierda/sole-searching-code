# Assets

CC0 or CC-BY 4.0 only; no NC, SA or proprietary licenses. Record every asset in
`assets.csv` (id, type, source, url, license, attribution) so datasets stay
redistributable. CC-BY assets need attribution: publish the attribution column of
`assets.csv` with every dataset. Asset files themselves are not committed.

| Folder | Source | License | How to get it |
|---|---|---|---|
| `floors/`, `fabrics/`, `hdris/` | Poly Haven | CC0 | `python3 generator/fetch_polyhaven.py` |
| `shoes/` (GSO scans, `rubber_boots`) | Google Scanned Objects, Poly Haven | CC-BY 4.0, CC0 | `python3 generator/fetch_gso_shoes.py` |
| `shoes/` (`.glb`: flip-flops, slides, sandals, slippers, closed) | Objaverse (Sketchfab) | CC-BY 4.0 | `python3 generator/fetch_distractors.py --footwear` |
| `distractors/<category>/` (animals, bags, paper, litter) | Objaverse (Sketchfab) | CC-BY 4.0 | `python3 generator/fetch_distractors.py` |
| `distractors/<category>/` (street objects, trash bag, bottles) | Poly Haven | CC0 | `python3 generator/fetch_distractors.py` |

The curated download lists are `generator/distractor_assets.csv` and
`generator/footwear_assets.csv` (picked by eye from Objaverse-LVIS thumbnails for realism,
2026-09-30 and 2026-10-01). Every downloaded model is in `assets.csv`, also the ones that
were rejected afterwards in the audit renders (`scripts/audit_distractors.py`,
`scripts/audit_footwear.py`); rejected ids are listed under `exclude` in `configs/v1.yaml`
and never rendered.
