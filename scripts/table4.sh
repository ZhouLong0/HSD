#!/usr/bin/env bash
# Table 4 (parent-step prior weighting x substep score aggregation, Qwen2.5-VL-7B).
#
# Table 4 needs no extra GPU run: it re-scores the saved per-event outputs of the Table 1
# Qwen2.5-VL cells (configs/table1/htstep_qwen25.sh, configs/table1/ego4dgs_qwen25.sh) under
# the four PSPW / aggregation variants.
#
# Usage:  bash scripts/table4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct
HT=results/htstep/$BASE/table1_htstep_qwen25
EG=results/ego4dgs/$BASE/table1_ego4dgs_qwen25

[ -d "$HT" ] && python tools/rescore_table4_htstep.py --exp_dir "$HT" | tail -1
[ -d "$EG" ] && python tools/rescore_table4_ego4dgs.py --exp_dir "$EG" | tail -1

python - "$HT" "$EG" <<'EOF'
import json, os, sys
ht, eg = sys.argv[1], sys.argv[2]
print("\nTable 4 (Qwen2.5-VL-7B)          HT-Step mAP @0.3 / @0.5 / @0.7 / avg@[0.3:0.7] (avg of 3)   |   Ego4D R@1")
for pspw, agg in (("false", "sum"), ("true", "sum"), ("false", "max"), ("true", "max")):
    variant = f"reweight_{pspw}__score_softmax_weighted_substep_{agg}"
    ht_s = eg_s = "-"
    f = os.path.join(ht, "posthoc_score_variants", variant, "val_seen_ap_by_tiou.json")
    if os.path.exists(f):
        m = json.load(open(f))
        t = [float(m[k]) * 100 for k in ("0.30", "0.50", "0.70")]
        avg5 = sum(map(float, m.values())) / len(m) * 100
        ht_s = " / ".join(f"{v:.2f}" for v in t) + f" / {avg5:.2f} ({sum(t) / 3:.2f})"
    mf = os.path.join(eg, "posthoc_score_variants", variant, "ego4d_goalstep_recall_metrics.json")
    if os.path.exists(mf):
        eg_s = f"{json.load(open(mf))['R@1'] * 100:.2f}"
    label = f"PSPW {'yes' if pspw == 'true' else 'no ':3s} Agg {agg.capitalize()}"
    print(f"  {label:20s} {ht_s:46s} | {eg_s}")
EOF
