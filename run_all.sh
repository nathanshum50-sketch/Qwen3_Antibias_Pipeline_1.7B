#!/usr/bin/env bash
# Convenience runner for the full pipeline on one machine (see README §7-8).
#   ./run_all.sh                 # full run
#   ./run_all.sh --smoke ...     # args are forwarded to every stage
# Stage 1 is CPU-only; stages 2-3 need one CUDA GPU (>=16 GB for the defaults).
set -euo pipefail
cd "$(dirname "$0")"

echo "== Stage 1: data prep =="
python 01_prep.py --out data "$@"

echo "== Stage 2: SFT =="
python 02_sft.py --data data --out outputs/sft "$@"

echo "== Stage 3: DPO =="
python 03_dpo.py --data data --sft-dir outputs/sft/merged --out outputs/dpo "$@"

echo "Done. Final model: outputs/dpo/merged"
