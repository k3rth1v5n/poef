#!/bin/zsh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate poef

SCRIPT="data_collection/pybullet_gto_planning_hardware_camera.py"
OUT_DIR="poef_dataset_hardware_v1"
LOGDIR="data_logs"

mkdir -p "$LOGDIR"

python "$SCRIPT" --out_dir "$OUT_DIR" --start 0    --end 360  > "$LOGDIR/log_0.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 360  --end 720  > "$LOGDIR/log_1.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 720  --end 1080 > "$LOGDIR/log_2.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 1080 --end 1440 > "$LOGDIR/log_3.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 1440 --end 1800 > "$LOGDIR/log_4.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 1800 --end 2160 > "$LOGDIR/log_5.txt" 2>&1 &
python "$SCRIPT" --out_dir "$OUT_DIR" --start 2160 --end 2520 > "$LOGDIR/log_6.txt" 2>&1 &

wait
echo "All done!"