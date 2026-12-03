#!/usr/bin/env bash
# Table 3, ALWAYS trigger, Ego4D Goal-Step (Qwen2.5-VL-7B).
#
# Usage:  bash configs/table3/ego4dgs_always.sh [START_IDX END_IDX]
# Runs videos [START_IDX, END_IDX) (default: all) on one GPU and writes
#   results/ego4dgs/chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct/table3_ego4dgs_always/shard_<START_IDX>/
set -euo pipefail
cd "$(dirname "$0")/../.."
START_IDX="${1:-0}"
END_IDX="${2:-1000000}"

python -u run_grounding.py \
    --dataset ego4dgs \
    --model_name Qwen/Qwen2.5-VL-7B-Instruct \
    --chunking_mode cc_segments \
    --cc_segments_root assets/events/ego4dgs/set_b \
    --cc_max_frames_per_chunk 24 \
    --method both \
    --refinement_trigger always \
    --entropy_threshold 0.05 \
    --top_k_steps 10 \
    --substep_step_aggregation max \
    --refined_prediction_score_source softmax_weighted_substep_max \
    --step_to_substep_reweighting \
    --include_step_in_substeps \
    --substeps_path assets/substeps/ego4dgs.json \
    --merged_segment_score_aggregation mean \
    --chunk_duration 2.0 \
    --num_frames_per_chunk 4 \
    --seed 42 \
    --exp_id "table3_ego4dgs_always/shard_${START_IDX}" \
    --start_idx "$START_IDX" \
    --end_idx "$END_IDX"
