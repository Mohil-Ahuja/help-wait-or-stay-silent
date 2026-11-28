#!/bin/bash
#SBATCH --job-name=holo-feats
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/%u/holo/logs/%x-%j.out
# Frozen CLIP + MViT features for every HoloAssist mistake (holo_feats.py). Videos: HoloAssist video_compress.tar (CDLAv2).
set -e
source ~/envs/amlc/bin/activate
export HF_HOME=/scratch/$USER/hf TORCH_HOME=/scratch/$USER/torch HF_HUB_OFFLINE=1
cd /scratch/$USER/holo
nvidia-smi -L 2>/dev/null || echo 'CPU run'
export OMP_NUM_THREADS=28
python holo_feats.py ${VROOT:-video} ${CSV:-holo_mistakes.csv} ${OUT:-holo_feats.npz} 10
