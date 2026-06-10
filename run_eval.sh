#!/bin/bash
# Reproduce Table I from the paper: 3 sequences × 5 seeds, 1°/5cm perturbation.
#
# Usage:
#   ./run_eval.sh
#   ./run_eval.sh --seeds "0 1 2"     # run only seeds 0,1,2
#   ./run_eval.sh --seq straight      # run only one sequence
#
# Results are printed to stdout and saved in output/eval_results.txt

set -e
cd "$(dirname "$0")"

SEEDS="0 1 2 3 4"
SEQS="straight turn zigzag"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds) SEEDS="$2"; shift 2 ;;
        --seq)   SEQS="$2";  shift 2 ;;
        *) shift ;;
    esac
done

RESULT_FILE="output/eval_results.txt"
mkdir -p output
echo "=== 3DGS-Calib Evaluation (1°/5cm perturbation) ===" | tee "$RESULT_FILE"
echo "Date: $(date)" | tee -a "$RESULT_FILE"
echo "" | tee -a "$RESULT_FILE"

TOTAL_ROT=0
TOTAL_TRANS=0
N=0

for SEQ in $SEQS; do
    case "$SEQ" in
        straight) CFG="configs/kitti360_seq0009_straight.yaml" ;;
        turn)     CFG="configs/kitti360_seq0009_turn.yaml" ;;
        zigzag)   CFG="configs/kitti360_seq0010_zigzag.yaml" ;;
        *) echo "Unknown sequence: $SEQ"; exit 1 ;;
    esac

    echo "=== Sequence: $SEQ ===" | tee -a "$RESULT_FILE"

    SEQ_ROT=0
    SEQ_TRANS=0
    SEQ_N=0

    for SEED in $SEEDS; do
        NAME="${SEQ}_s${SEED}"
        OUT_DIR="output/eval_${NAME}"

        if [ -f "${OUT_DIR}/ckpt_final.pt" ]; then
            echo "[SKIP] $NAME (already done)"
        else
            echo "[RUN]  $NAME ..."
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512 \
            python train.py --config "$CFG" --name "eval_${NAME}" \
                --perturb --seed "$SEED" 2>&1 | tail -5
        fi

        # Extract final calibration error from training output
        RESULT=$(python - <<EOF
import torch, numpy as np, sys
sys.path.insert(0, '.')
import yaml
from data.kitti360 import KITTI360Dataset
from gscalib.calibration import CalibrationModel

cfg = yaml.safe_load(open('$CFG'))
dataset = KITTI360Dataset(
    data_root=cfg['data']['data_root'],
    sequence=cfg['data'].get('sequence','2013_05_28_drive_0009_sync'),
    cameras=cfg['data']['cameras'],
    n_frames=cfg['data']['n_frames'],
    frame_start=cfg['data'].get('frame_start',0),
    frame_stride=cfg['data'].get('frame_stride',1),
    image_crop_top=cfg['data']['image_crop_top'],
    max_lidar_range=cfg['data'].get('max_lidar_range',60.0),
)
ckpt = torch.load('${OUT_DIR}/ckpt_final.pt', map_location='cpu')
calib = CalibrationModel(n_cameras=len(dataset.cameras), init_cam_to_lidar=dataset.cam_to_lidar_init)
calib.load_state_dict(ckpt['calib'])
T_est  = calib.get_all_cam_to_lidar()[0].detach().numpy()
T_init = dataset.cam_to_lidar_init[0].numpy()
dR = T_est[:3,:3] @ T_init[:3,:3].T
rot_err = np.degrees(np.arccos(np.clip((np.trace(dR)-1)/2,-1,1)))
trans_err = np.linalg.norm(T_est[:3,3] - T_init[:3,3]) * 100
print(f'{rot_err:.3f} {trans_err:.1f}')
EOF
        )
        ROT=$(echo $RESULT | cut -d' ' -f1)
        TRANS=$(echo $RESULT | cut -d' ' -f2)
        echo "  seed=$SEED  cam0: Δrot=${ROT}°  Δtrans=${TRANS}cm" | tee -a "$RESULT_FILE"

        SEQ_ROT=$(python3 -c "print($SEQ_ROT + $ROT)")
        SEQ_TRANS=$(python3 -c "print($SEQ_TRANS + $TRANS)")
        SEQ_N=$((SEQ_N + 1))
    done

    AVG_ROT=$(python3 -c "print(f'{$SEQ_ROT/$SEQ_N:.3f}')")
    AVG_TRANS=$(python3 -c "print(f'{$SEQ_TRANS/$SEQ_N:.1f}')")
    echo "  --- $SEQ avg: Δrot=${AVG_ROT}°  Δtrans=${AVG_TRANS}cm ---" | tee -a "$RESULT_FILE"
    echo "" | tee -a "$RESULT_FILE"

    TOTAL_ROT=$(python3 -c "print($TOTAL_ROT + $SEQ_ROT)")
    TOTAL_TRANS=$(python3 -c "print($TOTAL_TRANS + $SEQ_TRANS)")
    N=$((N + SEQ_N))
done

AVG_ROT=$(python3 -c "print(f'{$TOTAL_ROT/$N:.3f}')")
AVG_TRANS=$(python3 -c "print(f'{$TOTAL_TRANS/$N:.1f}')")
echo "=== OVERALL: Δrot=${AVG_ROT}°  Δtrans=${AVG_TRANS}cm (paper: 0.45°/9.6cm) ===" | tee -a "$RESULT_FILE"
echo "Results saved to $RESULT_FILE"
