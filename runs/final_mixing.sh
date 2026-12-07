#!/usr/bin/env bash
# Final mixing runs on the workstation, queued after runs/final_synth.sh: the frozen generator
# (pilot 9, 4000 renders) + k real frames of one camera, and real-only k as reference; k = 50, 200, 1000;
# camera 1 (pool of 6-9 Oct) and camera 2 (pool of 16-17 Oct); 5 seeds. Real labels are OWLv2
# pseudo-labels (conf >= 0.205). best.pt is chosen on mAP50 on a separate day of the same camera
# (val_cam1: 10-11 Oct, val_cam2: 18 Oct; runs/make_valsets.sh), never on a test day.
# Mix sets are built as real files under WORK_ROOT/datasets/train_sets (the share has no symlinks);
# the real-only sets (oct_real*, cam2_real*) are the Mac's sets, copied there on 20 Oct 2026.
# Data, runs and logs live under WORK_ROOT: on the workstation a local copy (~/lowview-work, see .env), because the
# share drops whenever the lab VPN expires (every ~12 h); runs/sync_to_share.sh copies them to the share.
# Finished runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
LOG=$WORK_ROOT/logs/final_mixing; mkdir -p "$LOG"
echo "commit $(git rev-parse --short HEAD) start $(date)"
for cam in 1 2; do
  V=$D/val_cam$cam/val_list_linux.txt
  [ -f "$V" ] || sed "s|^${REAL_LIST_PREFIX:-/path/to/labeling/data/}|$D/|" "$D/val_cam$cam/val_list.txt" > "$V"
done
pool() { [ "$1" = 1 ] && echo "$D/pool_oct6_9/woonkamer" || echo "$D/pool_cam2/haven-test"; }
real_set() { [ "$1" = 1 ] && echo "oct_real$2" || echo "cam2_real$2"; }
for cam in 1 2; do for k in 50 200 1000; do
  n=p9_4000_cam${cam}_real$k
  [ -f "$D/train_sets/$n/info.json" ] || $PY train/build_train_set_files.py --name "$n" --synthetic v1_p9_4000 \
      --pool "$(pool $cam)" --real $k >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $n"; exit 1; }
  r=$(real_set $cam $k)
  [ -f "$D/train_sets/$r/info.json" ] && [ "$(ls "$D/train_sets/$r/images" | wc -l)" -ge "$(( k < 988 ? k : 988 ))" ] \
      || { echo "real-only set $r missing or incomplete"; exit 1; }   # camera-1 pool has 988 frames
done; done
# the sets are built while final_synth.sh still trains; training waits until it is done
while [ ! -f "$WORK_ROOT/logs/final_synth/final_synth.done" ]; do sleep 300; done
for s in 0 1 2 3 4; do for cam in 1 2; do for k in 50 200 1000; do
  for n in p9_4000_cam${cam}_real$k $(real_set $cam $k); do
    name=final_mix_${n}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$D/train_sets/$n" --name "$name" --seed $s --epochs 50 \
      --val-list "$D/val_cam$cam/val_list_linux.txt" --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
done; done; done
echo "done $(date)" > "$LOG/final_mixing.done"
