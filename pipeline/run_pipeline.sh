#!/usr/bin/env bash
# The pipeline: data -> trained networks -> the files of rtl/gen/<session>/.
#   run_pipeline.sh train    <data_dir>   trains on the training and validation blocks of the three sessions and fits
#                                         the read-out to the circuit (models/; CPU, one thread, deterministic)
#   run_pipeline.sh generate <session>    writes rtl/gen/<session>/ (the shared constants, identical for all
#                                         sessions, with the ROM columns as sky130 cells under NEAT_SYNTH, and the
#                                         session's configuration image) and the session's affine read-out into
#                                         submission.json
#   run_pipeline.sh all      <data_dir>   both, for the three sessions
# Needs only Python with torch and numpy (NEAT_PYTHON, else python3). The test block is never used.
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"
PY="${NEAT_PYTHON:-python3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # same arithmetic on every run
# PyTorch and the maths libraries held to the AVX2 instructions, as in the baseline, so that computers with an Intel
# processor train the same weights (FAQ.md). AMD processors train other weights.
# This training runs on the CPU only.
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
SESSIONS="indy_20160622_01 indy_20160630_01 indy_20170131_02"
K2=4,6,8                                     # leak shifts of the spiking read-out integrators (training and circuit)
# the spiking network: 3 members of 80 LIF neurons with leak shifts 4, 5 and 6 (one per third of a member), 3000
# steps, recency-weighted chunks (half-life 120000 bins), weights kept in range, weight decay 3e-4, event-drop copies 0.3
TRAIN=(--seeds 801,802,803 --H 80 --k1 4,5,6 --k2 "$K2" --steps 3000 --L 512 --chunks 11 --fit trainval
       --recency 120000 --clamp_w --wd 3e-4 --aug 0.3)
# the circuit: 14-bit membranes; the spiking read-out is fitted once more below, jointly with the filter network
EXPORT=(--k2 "$K2" --lam 1.0 --hp 11 --v_bits 14 --null_bins 5000 --null_weight 10
        --round_to 8 --clips 1,.7,.5,.35,.25,.18,.125)
FB_SEED=11                                   # the filter network's seed
export SNN_DEVICE=cpu FB_DEVICE=cpu
case "${1:-}" in
  train)
    D="$(cd "${2:?usage: run_pipeline.sh train <data_dir>}" && pwd)"
    mkdir -p "$B/models/raw"
    "$PY" "$B/pipeline/snn_train.py" --data "$D" --out "$B/models/raw" "${TRAIN[@]}"
    "$PY" "$B/pipeline/export.py" "$B/models/raw/model.pt" "$D" "$B/models" "${EXPORT[@]}"
    FB_DATA="$D" FIT=trainval OUT="$B/models/raw" "$PY" "$B/pipeline/train_fb.py" "$FB_SEED"
    cp "$B/models/raw/fbB_s$FB_SEED.npz" "$B/models/fb.npz"
    "$PY" "$B/pipeline/fit_joint.py" "$D" "$B/models" ;;
  generate)
    S="${2:?usage: run_pipeline.sh generate <session>}"
    "$PY" "$B/pipeline/gen_hyb.py" "$B/models/$S/hybrid.npz" "$B/rtl/gen/$S"
    "$PY" "$B/pipeline/update_submission.py" "$B/submission.json" "$S" "$B/rtl/gen/$S/affine.json" ;;
  all)
    "$0" train "${2:?usage: run_pipeline.sh all <data_dir>}"
    for S in $SESSIONS; do "$0" generate "$S"; done ;;
  *)
    echo "usage: $0 train <data_dir> | generate <session> | all <data_dir>"; exit 2 ;;
esac
