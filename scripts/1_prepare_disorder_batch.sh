#!/usr/bin/env bash
# Run from the new batch root; the shared preparer ignores ordered CSV rows.
set -euo pipefail
SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
export PREPARE_KIND=disorder
exec bash "$SCRIPT_DIR/1_prepare_gpumd_batch.sh" "${1:-sbatch_list.csv}"
