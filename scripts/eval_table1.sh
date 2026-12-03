#!/usr/bin/env bash
# Score every Table 1 cell that has results under results/ and print a summary table.
#
# Usage:  bash scripts/eval_table1.sh
set -uo pipefail
cd "$(dirname "$0")/.."

declare -A MODEL_DIR=(
    [internvl25]=OpenGVLab__InternVL2_5-8B
    [qwen25]=Qwen__Qwen2.5-VL-7B-Instruct
    [qwen3]=Qwen__Qwen3-VL-8B-Instruct
)

for prefix in "" "oracle_"; do
    for backbone in internvl25 qwen25 qwen3; do
        exp=results/htstep/chunk_step_classifier/${MODEL_DIR[$backbone]}/table1_${prefix}htstep_${backbone}
        if [ -d "$exp" ]; then
            echo "== ${prefix}htstep_${backbone}"
            python eval_htstep.py --exp_dir "$exp" | tail -1
        fi
        exp=results/ego4dgs/chunk_step_classifier/${MODEL_DIR[$backbone]}/table1_${prefix}ego4dgs_${backbone}
        if [ -d "$exp" ]; then
            echo "== ${prefix}ego4dgs_${backbone}"
            python eval_ego4d.py --predictions_input "$exp" | tail -1
        fi
    done
done

python - <<'EOF'
import json, os
rows = [("HSD", ""), ("Oracle", "oracle_")]
dirs = {"internvl25": "OpenGVLab__InternVL2_5-8B", "qwen25": "Qwen__Qwen2.5-VL-7B-Instruct",
        "qwen3": "Qwen__Qwen3-VL-8B-Instruct"}
print("\nTable 1 (HT-Step mAP @0.3 / @0.5 / @0.7 / avg@[0.3:0.7]   |   Ego4D Goal-Step R@1, IoU 0.3)")
for label, prefix in rows:
    for bb, md in dirs.items():
        ht = f"results/htstep/chunk_step_classifier/{md}/table1_{prefix}htstep_{bb}/val_seen_ap_by_tiou.json"
        eg = f"results/ego4dgs/chunk_step_classifier/{md}/table1_{prefix}ego4dgs_{bb}/ego4d_goalstep_recall_metrics.json"
        ht_s = eg_s = "-"
        if os.path.exists(ht):
            m = json.load(open(ht))
            vals = [float(m[k]) * 100 for k in ("0.30", "0.50", "0.70")]
            avg = sum(float(v) for v in m.values()) / len(m) * 100
            ht_s = " / ".join(f"{v:.2f}" for v in vals + [avg])
        if os.path.exists(eg):
            m = json.load(open(eg))
            eg_s = f"{m['R@1'] * 100:.2f}  ({m['evaluated_videos']} videos)"
        print(f"{label:7s} {bb:11s} {ht_s:32s} | {eg_s}")
EOF
