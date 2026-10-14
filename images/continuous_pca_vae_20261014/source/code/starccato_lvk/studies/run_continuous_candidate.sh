#!/usr/bin/env bash
set -euo pipefail
study_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$study_repo"
export PYTHONPATH="$study_repo/studies${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
exec uv run --no-sync python studies/faithful_pca_vae.py continuous "$@"
