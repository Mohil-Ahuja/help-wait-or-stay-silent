#!/bin/bash
#SBATCH --job-name=hti-video
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/%u/hti/code/logs/%x-%j.out
set -e
source ~/envs/amlc/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TORCH_HOME=/scratch/$USER/torch
W=/scratch/$USER/hti
cd /scratch/$USER/hti/code
nvidia-smi -L
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
if [ ! -d $W/raw/videos/IMPACT-v1.1 ]; then
  python unzip_parts.py $W/raw/part.?? $W/raw/videos
fi
echo "videos: $(find $W/raw/videos -name '*.mp4' | wc -l)"
if [ ! -f $W/clips.npz ]; then
  python extract_clips.py $W/raw/videos episodes.csv $W/clips.npz 14
fi
for c in d1 pre d2; do
  python finetune.py $W/clips.npz episodes.csv $c results/ft_${c}_s0.csv 0 ${EPOCHS:-6}
done
