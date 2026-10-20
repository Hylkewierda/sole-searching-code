#!/bin/bash
# Copy the local working copy (WORK_ROOT) to the share (DATA_ROOT): renders, models, logs.
# Never deletes anything on either side. Does nothing (exit 0) when the share is not reachable,
# so a dropped VPN never stops a job; the next call catches up.
#   bash runs/sync_to_share.sh [subpath ...]     e.g. renders/ablation/no_swing models/runs
cd "$(dirname "$0")/.." || exit 1
source ./env.sh > /dev/null || exit 1
[ "$WORK_ROOT" = "$DATA_ROOT" ] && exit 0
if [ ! -d "$DATA_ROOT" ] || [ ! -w "$DATA_ROOT" ]; then echo "$(date '+%m-%d %H:%M') sync skipped: share not reachable"; exit 0; fi
[ $# -eq 0 ] && set -- renders models logs
for sub in "$@"; do
  [ -e "$WORK_ROOT/$sub" ] || continue
  mkdir -p "$DATA_ROOT/$(dirname "$sub")"
  if rsync -ah --exclude .DS_Store --exclude '._*' "$WORK_ROOT/$sub" "$DATA_ROOT/$(dirname "$sub")/"; then
    echo "$(date '+%m-%d %H:%M') synced $sub"
  else
    echo "$(date '+%m-%d %H:%M') sync of $sub interrupted, will retry next time"
  fi
done
exit 0
