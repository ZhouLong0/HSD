# The evaluation functions in this file are adapted from the HT-Step evaluation code
# (https://github.com/facebookresearch/htstep, MIT License, Copyright (c) 2024 Meta Platforms, Inc.
# and affiliates), which is itself modified from ActionFormer (MIT License). See THIRD_PARTY_NOTICES.md.

"""
Convert HTStep chunk-classifier outputs into the prediction CSV expected by the
HTStep evaluator, then compute the grounding metrics in one script.

Supported input layouts:
- Flat experiment folder with results_segments.json
- Flat experiment folder with per-video *_segments.json files
- Sharded experiment folder with shard_*/results_segments.json
- Sharded experiment folder with shard_*/*_segments.json

Outputs (saved under the experiment root by default):
- predictions.csv
- <split>_ap.txt
- <split>_ap_by_tiou.json
"""

import argparse
import json
import os
from glob import glob
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_segment_results_dict(path: str) -> Dict[str, List[Dict[str, Any]]]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict in merged segment file: {path}")
    return {
        str(video_id): list(segments) if isinstance(segments, list) else []
        for video_id, segments in payload.items()
    }


def _merge_segment_results(
    target: Dict[str, List[Dict[str, Any]]],
    source: Dict[str, List[Dict[str, Any]]],
    source_label: str,
) -> None:
    for video_id, segments in source.items():
        if video_id in target:
            raise ValueError(
                f"Duplicate video_id '{video_id}' encountered while loading segment results from {source_label}"
            )
        target[video_id] = segments


def load_segment_results_from_exp_dir(exp_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    exp_dir = os.path.normpath(exp_dir)

    merged_path = os.path.join(exp_dir, "results_segments.json")
    if os.path.exists(merged_path):
        print(f"Loading merged segment file: {merged_path}")
        return _load_segment_results_dict(merged_path)

    shard_merged_paths = sorted(glob(os.path.join(exp_dir, "shard_*", "results_segments.json")))
    if shard_merged_paths:
        merged: Dict[str, List[Dict[str, Any]]] = {}
        for path in shard_merged_paths:
            shard_payload = _load_segment_results_dict(path)
            _merge_segment_results(merged, shard_payload, path)
        print(
            f"Loaded {len(shard_merged_paths)} shard-level results_segments.json files "
            f"with {len(merged)} unique videos."
        )
        return merged

    root_segment_paths = sorted(glob(os.path.join(exp_dir, "*_segments.json")))
    root_segment_paths = [
        path
        for path in root_segment_paths
        if os.path.basename(path) != "results_segments.json"
    ]
    shard_segment_paths = sorted(glob(os.path.join(exp_dir, "shard_*", "*_segments.json")))
    shard_segment_paths = [
        path
        for path in shard_segment_paths
        if os.path.basename(path) != "results_segments.json"
    ]
    segment_paths = root_segment_paths + shard_segment_paths

    if not segment_paths:
        raise FileNotFoundError(
            "No chunk-classifier segment outputs found. Expected one of: "
            "results_segments.json, shard_*/results_segments.json, or *_segments.json "
            f"under {exp_dir}"
        )

    merged: Dict[str, List[Dict[str, Any]]] = {}
    duplicate_count = 0
    for path in segment_paths:
        payload = _load_json(path)
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in per-video segment file: {path}")

        video_id = os.path.basename(path).replace("_segments.json", "")
        if video_id in merged:
            duplicate_count += 1
            continue
        merged[video_id] = payload

    print(
        f"Loaded {len(segment_paths)} per-video segment files "
        f"with {len(merged)} unique videos (duplicates skipped: {duplicate_count})."
    )
    return merged


def build_prediction_rows(
    segment_results: Dict[str, List[Dict[str, Any]]],
    background_step_id: int = -1,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for video_idx, video_id in enumerate(sorted(segment_results.keys())):
        segments = segment_results[video_id]

        for seg_idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue

            step_id = seg.get("step_id")
            if step_id is None:
                continue
            step_id = int(step_id)
            if step_id == background_step_id:
                continue

            rows.append(
                {
                    "Unnamed: 0": video_idx * 1000 + seg_idx,
                    "video-id": video_id,
                    "t-start": float(seg["t_start"]),
                    "t-end": float(seg["t_end"]),
                    "label": step_id,
                    "score": float(seg.get("score", 1.0)),
                }
            )

    return rows


def parse_tiou_thresholds(raw_value: Any) -> np.ndarray:
    if isinstance(raw_value, np.ndarray):
        return raw_value.astype(float)
    if isinstance(raw_value, (list, tuple)):
        return np.asarray(raw_value, dtype=float)
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            raise ValueError("Empty --tiou_thresholds value.")
        parts = [part.strip() for part in stripped.split(",") if part.strip()]
        return np.asarray([float(part) for part in parts], dtype=float)
    return np.asarray(raw_value, dtype=float)


# ---------------------------------------------------------------------------
# Copied from 04_htstep_metrics.py so that the original file does not need to
# be modified.

def remove_duplicate_annotations(ants, tol=1e-3):
    valid_events = []
    for event in ants:
        if 'label_id' not in event:
            event['label_id'] = str(int(event['id']) - 1)
        s, e, l = event['segment'][0], event['segment'][1], event['label_id']
        if (e - s) >= tol:
            valid = True
        else:
            valid = False
        for p_event in valid_events:
            if ((abs(s-p_event['segment'][0]) <= tol)
                and (abs(e-p_event['segment'][1]) <= tol)
                and (l == p_event['label_id'])
            ):
                valid = False
                break
        if valid:
            valid_events.append(event)
    return valid_events


def load_gt_seg_from_json(json_db, split=None, label='label_id', label_offset=0):

    vids, starts, stops, labels = [], [], [], []
    for k, v in json_db.items():
        if (split is not None) and v['subset'].lower() != split:
            continue
        ants = remove_duplicate_annotations(v['annotations'])
        vids += [k] * len(ants)
        for event in ants:
            starts += [float(event['segment'][0])]
            stops += [float(event['segment'][1])]
            if isinstance(event[label], (Tuple, List)):
                label_id = 0
                for i, x in enumerate(event[label][::-1]):
                    label_id += label_offset**i + int(x)
            else:
                label_id = int(event[label])
            labels += [label_id]

    gt_base = pd.DataFrame({
        'video-id': vids,
        't-start': starts,
        't-end': stops,
        'label': labels
    })

    return gt_base


def load_pred_seg_from_json(json_file, label='label_id', label_offset=0):
    with open(json_file, "r", encoding="utf8") as f:
        json_db = json.load(f)

    vids, starts, stops, labels, scores = [], [], [], [], []
    for k, v, in json_db.items():
        vids += [k] * len(v)
        for event in v:
            starts += [float(event['segment'][0])]
            stops += [float(event['segment'][1])]
            if isinstance(event[label], (Tuple, List)):
                label_id = 0
                for i, x in enumerate(event[label][::-1]):
                    label_id += label_offset**i + int(x)
            else:
                label_id = int(event[label])
            labels += [label_id]
            scores += [float(event['scores'])]

    pred_base = pd.DataFrame({
        'video-id': vids,
        't-start': starts,
        't-end': stops,
        'label': labels,
        'score': scores
    })

    return pred_base


def compute_average_precision_detection(
    ground_truth,
    prediction,
    tiou_thresholds=np.linspace(0.1, 0.5, 5)
):
    ap = np.zeros(len(tiou_thresholds))
    if prediction.empty:
        return ap

    npos = float(len(ground_truth))
    lock_gt = np.ones((len(tiou_thresholds), len(ground_truth))) * -1
    sort_idx = prediction['score'].values.argsort()[::-1]
    prediction = prediction.loc[sort_idx].reset_index(drop=True)

    tp = np.zeros((len(tiou_thresholds), len(prediction)))
    fp = np.zeros((len(tiou_thresholds), len(prediction)))

    ground_truth_gbvn = ground_truth.groupby('video-id')

    for idx, this_pred in prediction.iterrows():
        try:
            ground_truth_videoid = ground_truth_gbvn.get_group(this_pred['video-id'])
        except Exception:
            fp[:, idx] = 1
            continue

        this_gt = ground_truth_videoid.reset_index()
        tiou_arr = segment_iou(
            this_pred[['t-start', 't-end']].values,
            this_gt[['t-start', 't-end']].values
        )
        tiou_sorted_idx = tiou_arr.argsort()[::-1]
        for tidx, tiou_thr in enumerate(tiou_thresholds):
            for jdx in tiou_sorted_idx:
                if tiou_arr[jdx] < tiou_thr:
                    fp[tidx, idx] = 1
                    break
                if lock_gt[tidx, this_gt.loc[jdx]['index']] >= 0:
                    continue
                tp[tidx, idx] = 1
                lock_gt[tidx, this_gt.loc[jdx]['index']] = idx
                break

            if fp[tidx, idx] == 0 and tp[tidx, idx] == 0:
                fp[tidx, idx] = 1

    tp_cumsum = np.cumsum(tp, axis=1).astype(float)
    fp_cumsum = np.cumsum(fp, axis=1).astype(float)
    recall_cumsum = tp_cumsum / npos

    precision_cumsum = tp_cumsum / (tp_cumsum + fp_cumsum)

    for tidx in range(len(tiou_thresholds)):
        ap[tidx] = interpolated_prec_rec(precision_cumsum[tidx, :], recall_cumsum[tidx, :])

    return ap


def segment_iou(target_segment, candidate_segments):
    tt1 = np.maximum(target_segment[0], candidate_segments[:, 0])
    tt2 = np.minimum(target_segment[1], candidate_segments[:, 1])
    segments_intersection = (tt2 - tt1).clip(0)
    segments_union = (candidate_segments[:, 1] - candidate_segments[:, 0]) \
                     + (target_segment[1] - target_segment[0]) - segments_intersection
    tIoU = segments_intersection.astype(float) / segments_union
    return tIoU


def interpolated_prec_rec(prec, rec):
    mprec = np.hstack([[0], prec, [0]])
    mrec = np.hstack([[0], rec, [1]])
    for i in range(len(mprec) - 1)[::-1]:
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1::] != mrec[0:-1])[0] + 1
    ap = np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx])
    return ap


class ANETdetectionGrouped(object):
    def __init__(
        self,
        ants,
        split=None,
        tiou_thresholds=np.linspace(0.1, 0.5, 5),
        label='label_id',
        label_offset=0,
        num_workers=8,
        dataset_name=None,
        label_groups=None,
    ):

        assert label_groups is not None, 'Need to supply label groups'

        self.label = label
        self.tiou_thresholds = tiou_thresholds
        self.ap = None
        self.num_workers = num_workers
        self.dataset_name = dataset_name or 'dataset'

        self.split = split
        self.ground_truth = load_gt_seg_from_json(
            ants, split=self.split, label=label, label_offset=label_offset)

        self.activity_index = {j: i for i, j in enumerate(sorted(self.ground_truth['label'].unique()))}

        self.label_groups = label_groups
        self.all_og_steps_in_gt = self.ground_truth['label'].unique()
        self.group_index = {j: i for i, j in enumerate(sorted(set([self.label_groups[lab_id] for lab_id in self.all_og_steps_in_gt])))}
        self.lab2group_idx = {kk: self.group_index[self.label_groups[kk]] for kk in self.all_og_steps_in_gt}
        assert self.ground_truth['label'].isin(self.lab2group_idx).all()

        self.ground_truth['group'] = self.ground_truth['label'].replace(self.lab2group_idx)
        self.ground_truth['label'] = self.ground_truth['label'].replace(self.activity_index)

    def _get_predictions_with_label(self, prediction_by_label, label_name, cidx):
        try:
            res = prediction_by_label.get_group(cidx).reset_index(drop=True)
            return res
        except Exception:
            print("Warning: No predictions of label '%s' were provdied." % label_name)
            return pd.DataFrame()

    def wrapper_compute_average_precision(self, preds):
        ap = np.zeros((len(self.tiou_thresholds), len(self.activity_index)))
        ap_group = np.zeros((len(self.tiou_thresholds), len(set(self.lab2group_idx.values()))))

        ground_truth_by_group = self.ground_truth.groupby('group')
        prediction_by_group = preds.groupby('group')

        results = Parallel(n_jobs=self.num_workers)(
            delayed(compute_average_precision_detection)(
                ground_truth=ground_truth_by_group.get_group(cidx).reset_index(drop=True),
                prediction=self._get_predictions_with_label(prediction_by_group, label_name, cidx),
                tiou_thresholds=self.tiou_thresholds,
            ) for label_name, cidx in self.group_index.items())

        for i, cidx in enumerate(self.group_index.values()):
            ap_group[:, cidx] = results[i]

        return ap_group

    def evaluate(self, preds, verbose=True):
        if isinstance(preds, pd.DataFrame):
            assert 'label' in preds
        elif isinstance(preds, str) and os.path.isfile(preds):
            preds = load_pred_seg_from_json(preds, label=self.label)
        elif isinstance(preds, Dict):
            preds = pd.DataFrame({
                'video-id': preds['video-id'],
                't-start': preds['t-start'].tolist(),
                't-end': preds['t-end'].tolist(),
                'label': preds['label'].tolist(),
                'score': preds['score'].tolist()
            })

        self.ap = None
        preds = preds[preds['label'].isin(self.activity_index)].copy()

        preds['group'] = preds['label'].replace(self.lab2group_idx)
        preds['label'] = preds['label'].replace(self.activity_index)

        self.ap_group = self.wrapper_compute_average_precision(preds)

        mAP_group = self.ap_group.mean(axis=1)
        average_mAP_group = mAP_group.mean()
        tiou_to_map_group = {
            f"{float(tiou):.2f}": float(tiou_mAP)
            for tiou, tiou_mAP in zip(self.tiou_thresholds, mAP_group)
        }

        if verbose:
            print('[RESULTS] Action detection results on {:s}.'.format(self.dataset_name))
            block = ''
            for tiou, tiou_mAP in zip(self.tiou_thresholds, mAP_group):
                block += '\n|tIoU = {:.2f}: mAP = {:.2f} (%)'.format(tiou, tiou_mAP * 100)
            print(block)
            print(f'Average mAP_grouped {average_mAP_group * 100:.2f} (%)')

        return mAP_group, average_mAP_group, tiou_to_map_group


def evaluate_article_grounding(ants, results, taxonomy, split, tiou_thresholds):
    ants = {kk: vv for kk, vv in ants.items() if vv['subset'] == split}

    print(f'{len(ants)} annotations found for {split} split')

    act2steps = {kk: set(vv.global_step_index.values) for kk, vv in taxonomy.groupby('activity')}

    activity2step_ids = {kk: vv.global_step_index.values for kk, vv in taxonomy.groupby('activity')}
    activity2idx = {kk: ii for ii, (kk, vv) in enumerate(sorted(activity2step_ids.items(), key=lambda x: x[1][0]))}
    step_idx2activity_idx = {stp: activity2idx[act] for act, vv in activity2step_ids.items() for stp in vv}
    evaluator_group = ANETdetectionGrouped(
        ants,
        split,
        tiou_thresholds,
        label_groups=step_idx2activity_idx,
        label='id',
    )

    stepid2variation = {row.global_step_index: row.variation for _, row in taxonomy.iterrows()}
    vid2var = {}
    for vid, vid_annotations in ants.items():
        var = None
        for seg in vid_annotations['annotations']:
            if var is None:
                var = stepid2variation[seg['id']]
            assert var == stepid2variation[seg['id']]
        vid2var[vid] = var

    act2var2steps = {
        kk: {kkk: set(vvv.global_step_index.values) for kkk, vvv in vv.groupby('variation')}
        for kk, vv in taxonomy.groupby('activity')
    }

    keep = []
    for ii, (vid, lab) in enumerate(list(zip(results['video-id'].values, results.label.values))):
        act = ants[vid]['activity']
        var = vid2var[vid]
        assert len(act2steps[act].intersection(act2var2steps[act][var])) == len(act2var2steps[act][var])
        if lab in act2var2steps[act][var]:
            keep.append(ii)

    results_grounding = results.iloc[keep]
    print(f"{split} split: evaluating {len(results_grounding):,} / {len(results):,} predictions on {len(results['video-id'].unique())} videos")

    output_dict = {}
    ap_group, output_dict['grounding mAP activity-grouped'], output_dict['grounding mAP activity-grouped by tIoU'] = evaluator_group.evaluate(results_grounding, verbose=True)

    for kk, vv in output_dict.items():
        if isinstance(vv, dict):
            print(f'{kk} = {vv}')
        else:
            print(f'{kk} = {100 * output_dict[kk]:.1f}%')

    return ap_group, output_dict['grounding mAP activity-grouped'], output_dict['grounding mAP activity-grouped by tIoU']


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert HTStep chunk-classifier outputs into prediction CSV and evaluate metrics in one step."
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        default=None,
        help=(
            "Chunk-classifier experiment directory (supports flat and shard-based layouts), "
            "e.g. results/htstep/chunk_step_classifier/htstep_both_05"
        ),
    )
    parser.add_argument(
        "--results_segments",
        type=str,
        default=None,
        help="Optional explicit path to a merged results_segments.json file. Overrides --exp_dir loading.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV path. Defaults to <exp_dir>/predictions.csv or <results_segments dir>/predictions.csv.",
    )
    parser.add_argument("--annotations_json", type=str, default='data/htstep/annotations.json')
    parser.add_argument("--taxonomy_csv", type=str, default='data/htstep/taxonomy.csv')
    parser.add_argument("--split", type=str, default='val_seen', choices=('val_seen',))
    parser.add_argument(
        "--tiou_thresholds",
        type=str,
        default="0.3,0.4,0.5,0.6,0.7",
        help="Comma-separated tIoU thresholds, e.g. 0.3,0.4,0.5,0.6,0.7",
    )
    parser.add_argument(
        "--background_step_id",
        type=int,
        default=-1,
        help="Optional background step id to exclude if present.",
    )
    args = parser.parse_args()

    if not args.exp_dir and not args.results_segments:
        parser.error("Provide either --exp_dir or --results_segments.")

    tiou_thresholds = parse_tiou_thresholds(args.tiou_thresholds)

    if args.results_segments:
        source_dir = os.path.dirname(os.path.abspath(args.results_segments))
        print(f"Loading segment results from merged file: {args.results_segments}")
        segment_results = _load_segment_results_dict(args.results_segments)
    else:
        source_dir = os.path.abspath(args.exp_dir)
        print(f"Loading segment results from experiment directory: {source_dir}")
        segment_results = load_segment_results_from_exp_dir(source_dir)

    print(f"  {len(segment_results)} videos loaded.")

    output_csv = args.output_csv or os.path.join(source_dir, "predictions.csv")

    print("Building CSV rows from chunk-classifier segments...")
    rows = build_prediction_rows(
        segment_results=segment_results,
        background_step_id=args.background_step_id,
    )
    print(f"  {len(rows)} rows written to evaluation format.")

    df = pd.DataFrame(rows, columns=["Unnamed: 0", "video-id", "t-start", "t-end", "label", "score"])
    df.set_index("Unnamed: 0", inplace=True)
    df.to_csv(output_csv)
    print(f"Saved prediction CSV to: {output_csv}")

    taxonomy = pd.read_csv(args.taxonomy_csv)
    annotations = json.load(open(args.annotations_json))
    predictions = pd.read_csv(open(output_csv))

    ap_group, grounding_map, grounding_map_by_tiou = evaluate_article_grounding(
        annotations,
        predictions,
        taxonomy,
        args.split,
        tiou_thresholds,
    )

    output_dir = os.path.dirname(output_csv)
    output_file = os.path.join(output_dir, f'{args.split}_ap.txt')
    with open(output_file, 'w') as f:
        f.write(f'{ap_group}\n')
    print(f'Grounding mAP saved to {output_file}')

    output_file_by_tiou = os.path.join(output_dir, f'{args.split}_ap_by_tiou.json')
    with open(output_file_by_tiou, 'w') as f:
        json.dump(grounding_map_by_tiou, f, indent=2)
    print(f'Per-threshold grounding mAP saved to {output_file_by_tiou}')


if __name__ == "__main__":
    main()
