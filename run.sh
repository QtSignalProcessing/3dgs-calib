#!/bin/bash
# 3DGS-Calib — launch training
#
# Usage:
#   ./run.sh                                                          # default config
#   ./run.sh --config configs/kitti360_seq0009_turn.yaml              # different sequence
#   ./run.sh --config configs/kitti360_seq0009_straight.yaml --perturb            # with perturbation
#   ./run.sh --config configs/kitti360_seq0009_straight.yaml --perturb --seed 42  # fixed seed
#   ./run.sh --config configs/kitti360_seq0009_straight.yaml --name my_run        # custom output name
#   ./run.sh --resume output/kitti360_seq0009_straight/ckpt_002000.pt             # resume
#   ./run.sh --config configs/kitti360_seq0009_straight.yaml --perturb \
#            --save_every 500    # save intermediate checkpoints for visualize.py --plot_progress
#
# All unknown args are forwarded to train.py directly.

set -e

# Activate conda/venv environment if needed (edit this line for your setup)
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate 3dgs_calib
# source ~/venv/bin/activate

cd "$(dirname "$0")"   # always run from the repo root

CONFIG="configs/kitti360_seq0009_straight.yaml"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG="$2"; shift 2 ;;
        *)
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512 \
python train.py --config "$CONFIG" "${EXTRA_ARGS[@]}"
