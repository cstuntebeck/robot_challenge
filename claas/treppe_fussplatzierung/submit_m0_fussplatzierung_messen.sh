#!/bin/bash
#SBATCH --job-name=claas_m0_fussplatzierung
#SBATCH --partition=gpu
#SBATCH --exclude=gpu-20-n[005-008]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/bigwork/nhkbrc2a/isaac/logs/slurm_claas_m0_fussplatzierung_%j.out
# M0 Fussplatzierung (Claas, 01.12.2026): misst ohne Training, wo L3 und L1 auf Treppen die Fuesse hinsetzen.
# Braucht keine RT-Kerne (keine Kamera). Ergebnisse: runs/claas/treppe_fussplatzierung/<jobid>/m0_<L3|L1>.json
# Parameter (--export): POLICIES ("L3 L1"), CKPT_L3, CKPT_L1, TRAIN_JOB (ersetzt CKPT_L3), NUM_ENVS (96), SIM_SECONDS (120), EXTRA
set -u
BASE=/bigwork/nhkbrc2a/isaac
POLICIES=${POLICIES:-L3 L1}
# Checkpoints laut runs/claas/g23_jobs.env (L3CK, L1CK)
CKPT_L3=${CKPT_L3:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teachereds/2026-11-23_18-39-15/model_19995.pt}
CKPT_L1=${CKPT_L1:-$BASE/runs/logs/rsl_rl/unitree_g1_claas_23_teacher/2026-11-19_22-45-10/model_9998.pt}
# TRAIN_JOB gesetzt (z. B. R1-Training): letzter Checkpoint dieses Laufs statt L3 (Policy-Typ L3 = EDS-Karte)
TRAIN_JOB=${TRAIN_JOB:-}
if [ -n "$TRAIN_JOB" ]; then
  source "$BASE/scripts/job_result.sh"
  RD=$(job_run_dir "$BASE/logs/slurm_claas_ms_${TRAIN_JOB}.out")
  CKPT_L3=$(job_last_checkpoint "$RD")
  [ -n "$CKPT_L3" ] || { echo "FEHLER: kein Checkpoint fuer Job $TRAIN_JOB"; exit 2; }
fi
NUM_ENVS=${NUM_ENVS:-96}
SIM_SECONDS=${SIM_SECONDS:-120}
EXTRA=${EXTRA:-}
echo "=== node: $(hostname) | policies=$POLICIES"
nvidia-smi -L
UNITREE=$BASE/vendor/unitree_rl_lab
export APPTAINERENV_UNITREE_RL_LAB=$UNITREE
export APPTAINERENV_PYTHONPATH=$BASE:$UNITREE/source/unitree_rl_lab:$BASE/vendor/pylib
RUN=$BASE/scripts/run_isaaclab.sh
ASSET_ROOT=$(dirname "$(find "$BASE/assets" -maxdepth 4 -type d -name NVIDIA | head -1)")
KIT_ARGS="--/persistent/isaac/asset_root/default=$ASSET_ROOT --/persistent/isaac/asset_root/cloud=$ASSET_ROOT --/persistent/isaac/asset_root/nvidia=$ASSET_ROOT"
OUT=$BASE/runs/claas/treppe_fussplatzierung/${SLURM_JOB_ID:-lokal}
mkdir -p "$OUT"
cd "$BASE/runs" || exit 2
rc_all=0
for P in $POLICIES; do
  CK_VAR=CKPT_$P
  CK=${!CK_VAR}
  echo "=== M0 $P mit $CK"
  bash "$RUN" /isaac-sim/python.sh "$BASE/claas/unitree_run.py" script \
    "$BASE/claas/treppe_fussplatzierung/m0_fussplatzierung_messen.py" \
    --policy "$P" --checkpoint "$CK" --out "$OUT" --num_envs "$NUM_ENVS" --seconds "$SIM_SECONDS" \
    --kit_args "$KIT_ARGS" $EXTRA
  if [ -f "$OUT/m0_$P.json" ]; then echo "M0_OK: $OUT/m0_$P.json"; else echo "FEHLER: kein Ergebnis fuer $P"; rc_all=3; fi
done
echo "M0_DONE rc=$rc_all"
exit $rc_all
