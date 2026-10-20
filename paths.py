"""Where the project's data lives: everything large hangs off one variable, DATA_ROOT.

DATA_ROOT comes from the environment, else from .env in the repository root, else the
default below (the robolab share mounted on the Mac). On the Linux workstation in the lab
only DATA_ROOT changes, to a path on that machine. The code itself stays in the repository;
assets, renders, datasets, models, logs and caches never go to the local disk.

    DATA_ROOT/assets      shoe models, distractors, floors, HDRIs, fabrics
    DATA_ROOT/renders     generator output, one folder per batch
    DATA_ROOT/datasets    evaluation sets with labels (Open Images test300, ...)
    DATA_ROOT/models      training runs and weights (models/runs/<name>/weights)
    DATA_ROOT/logs        logs, evaluation reports, run scripts
    DATA_ROOT/.cache      pip, HuggingFace, torch, Ultralytics, Blender temp, Open Images
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = "~/lowview-data"


def _from_env_file(key):
    env = REPO / ".env"
    if not env.exists():
        return None
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    return None


DATA_ROOT = Path(os.environ.get("DATA_ROOT") or _from_env_file("DATA_ROOT") or DEFAULT_DATA_ROOT).expanduser()
# WORK_ROOT: where jobs read and write while they run. Default: DATA_ROOT itself. On the Mac, where the
# VPN to the share drops now and then, it is a local working copy (~/lowview-work, same layout) that
# runs/sync_to_share.sh copies to DATA_ROOT after every block; the share stays the archive.
WORK_ROOT = Path(os.environ.get("WORK_ROOT") or _from_env_file("WORK_ROOT") or DATA_ROOT).expanduser()
ASSETS = WORK_ROOT / "assets"
RENDERS = WORK_ROOT / "renders"
DATASETS = WORK_ROOT / "datasets"
MODELS = WORK_ROOT / "models"
LOGS = WORK_ROOT / "logs"
CACHE = WORK_ROOT / ".cache"


def require_data_root():
    """Stop when the working root is not there or not writable. Without a separate WORK_ROOT that
    is the share itself, and nothing is ever written to the local disk instead."""
    if not WORK_ROOT.is_dir() or not os.access(WORK_ROOT, os.W_OK):
        raise SystemExit(f"WORK_ROOT {WORK_ROOT} is not mounted or not writable. Turn on eduVPN and "
                         "mount the data share, "
                         "or set DATA_ROOT/WORK_ROOT for this machine.")
    return WORK_ROOT


def data_path(p, base=None):
    """Resolve a path from a config or the command line. Absolute paths stay as they are;
    'assets/...' resolves under WORK_ROOT/assets; other relative paths under `base`
    (e.g. RENDERS for generator output, MODELS for runs). A leading 'output/' (old layout)
    is dropped, so old commands keep working."""
    p = Path(p)
    if p.is_absolute():
        return p
    parts = p.parts
    if parts and parts[0] == "assets":
        return ASSETS.joinpath(*parts[1:])
    if parts and parts[0] == "output":
        p = Path(*parts[1:]) if len(parts) > 1 else Path(".")
    return (base or WORK_ROOT) / p
