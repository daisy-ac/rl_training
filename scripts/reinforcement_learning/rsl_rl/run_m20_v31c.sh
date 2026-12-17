#!/usr/bin/env bash
set -euo pipefail

v1_checkpoint="${1:?Pass the V1 10k checkpoint path}"

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Rough-Deeprobotics-M20-Stair-Clearance-V3-Teacher-v0 \
    --num_envs 4096 \
    --max_iterations 10000 \
    --seed 42 \
    --run_name v31c_from_v1_original_gate \
    --finetune_checkpoint "$v1_checkpoint" \
    --headless \
    'env.rewards.hipy_joint_pos_penalty.params.detect_descending=false' \
    'env.rewards.knee_joint_pos_penalty.params.detect_descending=false' \
    'env.rewards.hipy_joint_pos_penalty.params.use_original_height_gate=true' \
    'env.rewards.knee_joint_pos_penalty.params.use_original_height_gate=true' \
    '++env.rewards.hipy_joint_pos_penalty.params.high_terrain_penalty_scale=0.1' \
    '++env.rewards.knee_joint_pos_penalty.params.high_terrain_penalty_scale=0.1'
