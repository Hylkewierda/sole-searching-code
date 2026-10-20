# Source this before working on the project:   source env.sh
# DATA_ROOT = the share (archive of all large files). WORK_ROOT = where jobs read and write while they
# run: the share itself, or (Mac, VPN drops) a local working copy that runs/sync_to_share.sh copies to
# the share after every block. Linux workstation: DATA_ROOT=/path/to/data in .env, no WORK_ROOT.
_repo="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_envval() { [ -f "$_repo/.env" ] && grep -E "^$1=" "$_repo/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"; }
export DATA_ROOT="${DATA_ROOT:-$(_envval DATA_ROOT)}"; export DATA_ROOT="${DATA_ROOT:-$HOME/lowview-data}"
export WORK_ROOT="${WORK_ROOT:-$(_envval WORK_ROOT)}"; export WORK_ROOT="${WORK_ROOT:-$DATA_ROOT}"
WORK_ROOT="${WORK_ROOT/#\~/$HOME}"; export WORK_ROOT
if [ ! -d "$WORK_ROOT" ] || [ ! -w "$WORK_ROOT" ]; then
  echo "WORK_ROOT $WORK_ROOT is not there or not writable."
  [ "$WORK_ROOT" = "$DATA_ROOT" ] && echo "Mount the data share or set DATA_ROOT in .env"
  return 1 2>/dev/null || exit 1
fi
if [ "$WORK_ROOT" != "$DATA_ROOT" ] && { [ ! -d "$DATA_ROOT" ] || [ ! -w "$DATA_ROOT" ]; }; then
  echo "note: share $DATA_ROOT not reachable now; jobs run in $WORK_ROOT and are copied to the share later"
fi
export PIP_CACHE_DIR="$WORK_ROOT/.cache/pip"
export UV_CACHE_DIR="$WORK_ROOT/.cache/uv"
export HF_HOME="$WORK_ROOT/.cache/huggingface"
export TORCH_HOME="$WORK_ROOT/.cache/torch"
# Ultralytics writes absolute paths (weights_dir, ...) into its settings.json, so the Mac and the Linux
# workstation each get their own settings folder on the share.
[ "$(uname)" = Linux ] && _yolo_cfg=ultralytics-linux || _yolo_cfg=ultralytics
export YOLO_CONFIG_DIR="$WORK_ROOT/.cache/$_yolo_cfg"
export BLENDER_TMP="$WORK_ROOT/.cache/blender_tmp"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$BLENDER_TMP" \
  "$WORK_ROOT/renders" "$WORK_ROOT/models/runs" "$WORK_ROOT/logs"
bproc() { "$_repo/.venv/bin/blenderproc" run --temp-dir "$BLENDER_TMP" --blender-install-path "$_repo/blender" "$@"; }
echo "DATA_ROOT=$DATA_ROOT  WORK_ROOT=$WORK_ROOT"
