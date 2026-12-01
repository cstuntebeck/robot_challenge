#!/bin/bash
#SBATCH --job-name=hm_s2s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/bigwork/nhkbrc2a/isaac/logs/slurm_claas_hm_s2s_%j.out
# Sim-to-Sim (MuJoCo) einer Policy mit Kamera-Hoehenkarte - Claas, 01.12.2026
#   sbatch --export=ALL,POLICY=<policy.pt>,DEPLOY=<deploy.yaml>,TAG=<name>[,S2S_STAIRS=0.10][,S2S_HM_ERR=ideal] \
#          claas/heightmap/run_hm_sim2sim.sh
cd /bigwork/nhkbrc2a/isaac
export PYTHONPATH=/bigwork/nhkbrc2a/isaac/claas/ext/pylib
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=$MUJOCO_GL
export OMP_NUM_THREADS=4
apptainer exec --nv -B /bigwork containers/isaac-lab-2.3.2.sif /isaac-sim/python.sh \
  claas/heightmap/hm_sim2sim.py "$POLICY" "$DEPLOY" "$TAG"
