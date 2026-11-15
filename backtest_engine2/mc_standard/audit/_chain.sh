#!/usr/bin/env bash
# Controls must pass before any audit result counts (SPEC section 8). Then project, then run.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m mc_standard.audit.run_audit run mc_standard/audit/results 15
