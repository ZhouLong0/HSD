#!/usr/bin/env bash
# Table 1, HSD InternVL2.5-8B, HT-Step.
#
# Usage:  bash configs/table1/htstep_internvl25.sh [START_IDX END_IDX]
# Runs videos [START_IDX, END_IDX) (default: all) on one GPU and writes
#   results/htstep/chunk_step_classifier/OpenGVLab__InternVL2_5-8B/table1_htstep_internvl25/shard_<START_IDX>/
# Split a dataset across GPUs by launching several index ranges; then score with
#   bash scripts/eval_table1.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
START_IDX="${1:-0}"
END_IDX="${2:-1000000}"

python -u run_grounding.py \
    --dataset htstep \
    --model_name OpenGVLab/InternVL2_5-8B \
    --chunking_mode cc_segments \
    --cc_segments_root assets/events/htstep/set_a \
    --cc_max_frames_per_chunk 16 \
    --substeps_path assets/substeps/htstep.json \
    --method both \
    --refinement_trigger entropy \
    --entropy_threshold 0.05 \
    --top_k_steps 10 \
    --substep_step_aggregation max \
    --refined_prediction_score_source softmax_weighted_substep_max \
    --merged_segment_score_aggregation mean \
    --step_to_substep_reweighting \
    --include_step_in_substeps \
    --skip_substep_refinement_when_top1_background \
    --chunk_duration 2.0 \
    --num_frames_per_chunk 4 \
    --seed 42 \
    --exp_id "table1_htstep_internvl25/shard_${START_IDX}" \
    --start_idx "$START_IDX" \
    --end_idx "$END_IDX"
