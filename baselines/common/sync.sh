#!/usr/bin/env bash
# Copy baselines/common/nanotb_common.py into every historical port directory so each submission stays self-contained.
set -euo pipefail
cd "$(dirname "$0")/.."
for d in speedrun/*/ slowrun_tiny/*/ slowrun_limited/*/ slowrun_twohour/*/; do
  [ -f "$d/train.py" ] || continue
  cp common/nanotb_common.py "$d/nanotb_common.py"
done
