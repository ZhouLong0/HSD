#!/usr/bin/env bash
# Table 2, OSEC events, no HSR (= Table 3 NONE), Ego4D Goal-Step (Qwen2.5-VL-7B).
#
# Usage:  bash configs/table2/ego4dgs_osec_zs.sh [START_IDX END_IDX]
# Runs videos [START_IDX, END_IDX) (default: all) on one GPU and writes
#   results/ego4dgs/chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct/table2_ego4dgs_osec_zs/shard_<START_IDX>/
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
    --method baseline \
    --merged_segment_score_aggregation mean \
    --chunk_duration 2.0 \
    --num_frames_per_chunk 4 \
    --seed 42 \
    --exp_id "table2_ego4dgs_osec_zs/shard_${START_IDX}" \
    --start_idx "$START_IDX" \
    --end_idx "$END_IDX"
