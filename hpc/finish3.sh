#!/bin/bash
set -e
C=/scratch/$USER/hti/code
cd /scratch/$USER/hti/raw && rm -f ego.zip
~/envs/amlc/bin/python $C/unzip_parts.py part.?? videos
find videos -name "*.mp4" | wc -l
cd $C && sbatch job.sh
