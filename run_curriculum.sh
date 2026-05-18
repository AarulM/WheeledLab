#!/bin/bash
set -e

# Setup
export WANDB_API_KEY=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
source ~/isaacsim/setup_conda_env.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WL
cd ~/isaacsim/IsaacLab/WheeledLab

LOGS_DIR=~/isaacsim/IsaacLab/WheeledLab/source/wheeledlab_rl/logs

get_latest_run() {
    ls -t "$LOGS_DIR" | head -n 1
}

run_stage() {
    local stage_num=$1
    local config_name=$2
    echo "================================================================"
    echo "[curriculum] STAGE $stage_num — $config_name"
    echo "================================================================"
    python source/wheeledlab_rl/scripts/train_rl.py --headless -r "$config_name"
}

# === STAGE 1 ===
run_stage 1 "RSS_VISUAL_STAGE1"
STAGE1_RUN=$(get_latest_run)
echo "[curriculum] Stage 1 run: $STAGE1_RUN"

# === STAGE 2 ===
python3 set_load_run.py RSS_VISUAL_STAGE2 "$STAGE1_RUN"
run_stage 2 "RSS_VISUAL_STAGE2"
STAGE2_RUN=$(get_latest_run)
echo "[curriculum] Stage 2 run: $STAGE2_RUN"

# === STAGE 3 ===
python3 set_load_run.py RSS_VISUAL_STAGE3 "$STAGE2_RUN"
run_stage 3 "RSS_VISUAL_STAGE3"
STAGE3_RUN=$(get_latest_run)
echo "[curriculum] Stage 3 run: $STAGE3_RUN"

# === STAGE 4 ===
python3 set_load_run.py RSS_VISUAL_STAGE4 "$STAGE3_RUN"
run_stage 4 "RSS_VISUAL_STAGE4"
STAGE4_RUN=$(get_latest_run)
echo "[curriculum] Stage 4 run: $STAGE4_RUN"

# === STAGE 5 ===
python3 set_load_run.py RSS_VISUAL_STAGE5 "$STAGE4_RUN"
run_stage 5 "RSS_VISUAL_STAGE5"
STAGE5_RUN=$(get_latest_run)

echo "================================================================"
echo "[curriculum] COMPLETE"
echo "  Stage 1: $STAGE1_RUN"
echo "  Stage 2: $STAGE2_RUN"
echo "  Stage 3: $STAGE3_RUN"
echo "  Stage 4: $STAGE4_RUN"
echo "  Stage 5: $STAGE5_RUN"
echo "================================================================"
