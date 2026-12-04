#!/usr/bin/env bash
# Copy baselines/common/nanotb_common.py into every baseline directory that bundles it so each submission stays self-contained.
set -euo pipefail
cd "$(dirname "$0")/.."
for d in arch/*/ speedrun/*/ slowrun_tiny/*/ slowrun_limited/*/ slowrun_twohour/*/; do
  [ -f "$d/train.py" ] || continue
  cp common/nanotb_common.py "$d/nanotb_common.py"
done
