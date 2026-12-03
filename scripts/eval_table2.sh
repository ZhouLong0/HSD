#!/usr/bin/env bash
# Score the Table 2 cells (OSEC x HSR, Qwen2.5-VL-7B) that have results and print Table 2.
# The OSEC + HSR cell is the Table 1 Qwen2.5-VL run (configs/table1/<dataset>_qwen25.sh).
#
# Usage:  bash scripts/eval_table2.sh
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct

for ds in htstep ego4dgs; do
    for cell in table2_${ds}_fixed_zs table2_${ds}_fixed_hsr table2_${ds}_osec_zs table1_${ds}_qwen25; do
        exp=results/$ds/$BASE/$cell
        [ -d "$exp" ] || continue
        echo "== $exp"
        if [ "$ds" = htstep ]; then
            python eval_htstep.py --exp_dir "$exp" | tail -1
        else
            python eval_ego4d.py --predictions_input "$exp" | tail -1
        fi
    done
done

python - <<'EOF'
import json, os
BASE = "chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct"
rows = [("no", "no", "table2_{}_fixed_zs"), ("no", "yes", "table2_{}_fixed_hsr"),
        ("yes", "no", "table2_{}_osec_zs"), ("yes", "yes", "table1_{}_qwen25")]
print("\nTable 2 (Qwen2.5-VL-7B)")
print(f"  {'OSEC':5s} {'HSR':5s} {'HT-Step mAP @0.3 / @0.5 / @0.7 / avg@[0.3:0.7]':48s} | Ego4D R@1, IoU 0.3")
for osec, hsr, cell in rows:
    ht_s = eg_s = "-"
    f = f"results/htstep/{BASE}/{cell.format('htstep')}/val_seen_ap_by_tiou.json"
    if os.path.exists(f):
        m = json.load(open(f))
        vals = [float(m[k]) * 100 for k in ("0.30", "0.50", "0.70")] + [sum(map(float, m.values())) / len(m) * 100]
        ht_s = " / ".join(f"{v:.2f}" for v in vals)
    f = f"results/ego4dgs/{BASE}/{cell.format('ego4dgs')}/ego4d_goalstep_recall_metrics.json"
    if os.path.exists(f):
        eg_s = f"{json.load(open(f))['R@1'] * 100:.2f}"
    print(f"  {osec:5s} {hsr:5s} {ht_s:48s} | {eg_s}")
EOF
