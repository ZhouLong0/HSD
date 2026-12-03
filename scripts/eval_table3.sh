#!/usr/bin/env bash
# Score the Table 3 cells (refinement trigger, Qwen2.5-VL-7B) that have results and print Table 3.
# NONE is the Table 2 "OSEC, no HSR" run; ENTROPY is the Table 1 Qwen2.5-VL run.
#
# Usage:  bash scripts/eval_table3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct

score() {  # $1 = dataset, $2 = experiment directory
    [ -d "$2" ] || return 0
    echo "== $2"
    if [ "$1" = htstep ]; then
        python eval_htstep.py --exp_dir "$2" | tail -1
    else
        python eval_ego4d.py --predictions_input "$2" | tail -1
    fi
}

for ds in htstep ego4dgs; do
    for cell in table2_${ds}_osec_zs table3_${ds}_always table1_${ds}_qwen25 table3_${ds}_oracle; do
        score "$ds" "results/$ds/$BASE/$cell"
    done
    for seed_dir in results/$ds/$BASE/table3_${ds}_random/seed_*; do
        score "$ds" "$seed_dir"
    done
done

python - <<'EOF'
import glob, json, os
BASE = "chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct"


def dirs(ds, cell):
    if cell.endswith("_random"):
        return sorted(glob.glob(f"results/{ds}/{BASE}/{cell}/seed_*"))
    return [f"results/{ds}/{BASE}/{cell}"]


def ht(exp_dirs):
    vals = []
    for d in exp_dirs:
        f = os.path.join(d, "val_seen_ap_by_tiou.json")
        if os.path.exists(f):
            m = json.load(open(f))
            vals.append([float(m[k]) * 100 for k in ("0.30", "0.50", "0.70")] + [sum(map(float, m.values())) / len(m) * 100])
    if not vals:
        return "-"
    mean = [sum(col) / len(col) for col in zip(*vals)]
    return " / ".join(f"{v:.2f}" for v in mean) + (f"  (mean of {len(vals)} seeds)" if len(vals) > 1 else "")


def eg(exp_dirs):
    vals = []
    for d in exp_dirs:
        f = os.path.join(d, "ego4d_goalstep_recall_metrics.json")
        if os.path.exists(f):
            vals.append(json.load(open(f))["R@1"] * 100)
    if not vals:
        return "-"
    return f"{sum(vals) / len(vals):.2f}" + (f"  (mean of {len(vals)} seeds)" if len(vals) > 1 else "")


rows = [("NONE", "table2_{}_osec_zs"), ("ALWAYS", "table3_{}_always"), ("RANDOM", "table3_{}_random"),
        ("ENTROPY", "table1_{}_qwen25"), ("ORACLE", "table3_{}_oracle")]
print("\nTable 3 (Qwen2.5-VL-7B)")
print(f"  {'Trigger':8s} {'HT-Step mAP @0.3 / @0.5 / @0.7 / avg@[0.3:0.7]':62s} | Ego4D R@1, IoU 0.3")
for label, cell in rows:
    print(f"  {label:8s} {ht(dirs('htstep', cell.format('htstep'))):62s} | {eg(dirs('ego4dgs', cell.format('ego4dgs')))}")
EOF
