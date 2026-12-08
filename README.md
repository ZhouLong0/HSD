<div align="center">

# Hierarchical Step Decomposition for Training-free Online Video Step Grounding

**Long Zhou**<sup>1</sup> &nbsp;·&nbsp; **Luca Zanella**<sup>1</sup> &nbsp;·&nbsp; **Paolo Rota**<sup>1</sup> &nbsp;·&nbsp; **Massimiliano Mancini**<sup>1</sup> &nbsp;·&nbsp; **Elisa Ricci**<sup>1,2</sup>

<sup>1</sup>University of Trento &nbsp;&nbsp;&nbsp; <sup>2</sup>Fondazione Bruno Kessler

**WACV 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2610.40153-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.40153)
[![Project Page](https://img.shields.io/badge/Project-Page-2563eb?logo=googlechrome&logoColor=white)](https://zhoulong0.github.io/hsd/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

HSD is a training-free method for **online** video step grounding: given a video stream and a
list of procedural steps, it decides which step is being performed and when, using only past
frames. A frozen Large Multimodal Model (LMM) is used in three stages:

1. **Online Semantic Event Construction (OSEC)** groups incoming 2-second segments into
   semantically coherent events.
2. **Zero-shot event-to-step grounding (ZS-ESG)** classifies each event over the candidate
   steps plus "None of the above".
3. **Hierarchical Step Refinement (HSR)** re-scores uncertain events against finer-grained
   substeps of the top candidate steps.

---

## 1. Installation

All experiments ran on a single NVIDIA A100 (64 GB) under Linux, with CUDA 12.6 and
Python 3.13.

```bash
git clone https://github.com/ZhouLong0/HSD.git && cd HSD

conda create -n hsd python=3.13 -y
conda activate hsd
pip install --upgrade pip setuptools wheel

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install torchcodec==0.2.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

**FFmpeg.** torchcodec needs the FFmpeg shared libraries (version 4–7). We used the `n7.1`
shared build from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds):

```bash
wget https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n7.1-latest-linux64-gpl-shared-7.1.tar.xz
mkdir -p $HOME/opt && tar -xf ffmpeg-n7.1-latest-linux64-gpl-shared-7.1.tar.xz -C $HOME/opt
export LD_LIBRARY_PATH=$HOME/opt/ffmpeg-n7.1-latest-linux64-gpl-shared-7.1/lib:$LD_LIBRARY_PATH
```

**Models.** The weights download from Hugging Face on first use. On machines without internet
access (e.g. cluster compute nodes), download them beforehand with `huggingface-cli download <id>`,
point `HF_HOME` at that cache, and set `HF_HUB_OFFLINE=1` in the job.

| Backbone | Hugging Face ID |
|---|---|
| InternVL2.5-8B | `OpenGVLab/InternVL2_5-8B` |
| Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Qwen3-VL-8B | `Qwen/Qwen3-VL-8B-Instruct` |

## 2. Datasets

Paths are read from [configs/datasets.json](configs/datasets.json). The expected layout is:

```
data/
├── htstep/
│   ├── annotations.json  taxonomy.csv  video_splits.json
│   └── videos/val_seen/<youtube_id>.{mp4,webm}        # 600 videos, ~57 GB
└── Ego4dgs/
    ├── annotations/goalstep_val.json
    └── frames/<video_uid>/000001.jpg ...              # 134 videos, ~2.2 TB
```

### 2.1 HT-Step (validation, seen activities)

The annotations come from the [official repository](https://github.com/facebookresearch/htstep)
(license CC-BY-NC 4.0):

```bash
git clone https://github.com/facebookresearch/htstep /tmp/htstep
mkdir -p data/htstep
cp /tmp/htstep/data/{annotations.json,taxonomy.csv,video_splits.json} data/htstep/
```

The 600 `val_seen` videos are YouTube videos. Download them with yt-dlp:

```bash
python tools/download_htstep_videos.py \
    --splits_json data/htstep/video_splits.json --split val_seen \
    --out_dir data/htstep/videos/val_seen
```

- The script can be re-run to resume. It lists any video that is no longer available.
- The evaluated video list, with frame rate and frame count, is
  [assets/splits/htstep_val_seen_videos.json](assets/splits/htstep_val_seen_videos.json). We
  used all 600 videos.
- The precomputed events are frame indices into these videos. A copy whose frame rate or
  length differs from the list will give different results.

### 2.2 Ego4D Goal-Step (validation)

Ego4D needs a signed license, which can take a few days.

1. Sign the license at <https://ego4ddataset.com>. AWS keys arrive by email and **expire
   after 14 days**.
2. Install the CLI and configure the keys:
   ```bash
   pip install ego4d awscli
   aws configure          # access key and secret; leave the region blank
   ```
3. Download the annotations:
   ```bash
   ego4d --output_directory data/Ego4dgs/raw --datasets annotations --benchmarks goalstep -y
   mkdir -p data/Ego4dgs/annotations
   cp data/Ego4dgs/raw/v2/annotations/goalstep_val.json data/Ego4dgs/annotations/
   ```
   Some CLI versions spell the flag `--benchmark`. Run `ego4d --help` to check.
4. Download only the 134 validation videos (about 65 GB). Do not download all of
   `full_scale`, which is about 5 TB.
   ```bash
   python -c "import json; print('\n'.join(v['video_uid'] for v in json.load(open('data/Ego4dgs/annotations/goalstep_val.json'))['videos']))" \
       > data/Ego4dgs/val_uids.txt
   ego4d --output_directory data/Ego4dgs/raw --datasets full_scale \
         --video_uid_file data/Ego4dgs/val_uids.txt -y
   ```
5. Choose how HSD reads the frames, with `frame_source` in `configs/datasets.json → ego4dgs`:
   - `"video"`: every frame is decoded from the videos in `videos_dir`
     (`data/Ego4dgs/raw/v2/full_scale`, where step 4 puts them) with torchcodec. Nothing to
     extract.
   - `"jpeg"` (the default): frames are read from JPEGs extracted at the native 30 fps (below). The paper's
     numbers were computed this way. Both give the same frames, but the JPEGs carry the
     compression of the extraction (a mean pixel difference below 1 of 255, PSNR about 46 dB),
     so Ego4D results with `"video"` can differ slightly from the paper's. The extraction
     rebuilds the paper's JPEGs byte for byte (OpenCV 4.13).

   To extract the JPEGs: this takes about 2.2 TB, so put the frames on a large disk and
   symlink or point `configs/datasets.json → ego4dgs.base_dir` at them. The extraction can be
   sharded:
   ```bash
   for i in $(seq 0 9); do
     python tools/extract_ego4d_frames.py \
         --ann data/Ego4dgs/annotations/goalstep_val.json \
         --videos-dir data/Ego4dgs/raw/v2/full_scale \
         --out-dir data/Ego4dgs/frames \
         --expected-fps 30 --num-shards 10 --shard-index $i &
   done; wait
   ```

## 3. Precomputed assets

All four tables are reproduced from precomputed events and substeps, which are included in
[assets/](assets):

| Path | Contents |
|---|---|
| `assets/events/<dataset>/<set>/<video>.json` | The event segments used in the paper, as `[start_frame, end_frame, caption]` triples. Each launcher in `configs/` names the set it uses |
| `assets/substeps/{htstep,ego4dgs}.json` | The substep decompositions used in the paper, 1–5 substeps per step |
| `assets/splits/htstep_val_seen_videos.json` | The 600 HT-Step videos we evaluated |
| `assets/ego4dgs/` | Canonical step map (from [BaGLM](https://github.com/lucazanella/baglm)) and step headlines (from NaSVA), used by the Ego4D loader and evaluator |

## 4. Reproducing Table 1

There is one launcher per Table 1 cell in [configs/table1/](configs/table1):

| | HT-Step | Ego4D Goal-Step |
|---|---|---|
| HSD | `htstep_{internvl25,qwen25,qwen3}.sh` | `ego4dgs_{internvl25,qwen25,qwen3}.sh` |
| Oracle | `oracle_htstep_{internvl25,qwen25,qwen3}.sh` | `oracle_ego4dgs_{internvl25,qwen25,qwen3}.sh` |

Each launcher runs on one GPU. It takes an optional video range, so a dataset can be split
across several GPUs or array jobs:

```bash
bash configs/table1/htstep_qwen25.sh              # all 600 videos
bash configs/table1/htstep_qwen25.sh 0 300        # videos [0, 300)
bash configs/table1/htstep_qwen25.sh 300 600      # videos [300, 600)
```

Results go to `results/<dataset>/chunk_step_classifier/<model>/table1_<cell>/shard_<start>/`.
When the runs finish, score every cell and print the table:

```bash
bash scripts/eval_table1.sh
```

**Metrics.**
- HT-Step: mAP at temporal IoU thresholds, computed per activity and averaged, following the
  official HT-Step protocol. The reported average is over tIoU {0.3, 0.4, 0.5, 0.6, 0.7}.
- Ego4D Goal-Step: Recall@1 at mIoU 0.3 at the step level, following the official protocol.

**Oracle rows.** These replace the events with the ground-truth step segments plus the
background gaps between them, and apply zero-shot grounding only.

## 5. Reproducing Table 2

Table 2 measures what each component of HSD contributes, with Qwen2.5-VL-7B on HT-Step and
Ego4D Goal-Step. It switches two components on and off:

- **OSEC.** With it, grounding runs on the precomputed events (`assets/events/<dataset>/set_b`).
  Without it, the video is cut into fixed, non-overlapping 2-second segments and each segment
  is grounded on its own (`--chunking_mode fixed`).
- **HSR.** With it, uncertain predictions are refined with substeps (`--method both`). Without
  it, only zero-shot grounding runs (`--method baseline`).

| OSEC | HSR | HT-Step launcher | Ego4D Goal-Step launcher |
|---|---|---|---|
| ✗ | ✗ | `configs/table2/htstep_fixed_zs.sh` | `configs/table2/ego4dgs_fixed_zs.sh` |
| ✗ | ✓ | `configs/table2/htstep_fixed_hsr.sh` | `configs/table2/ego4dgs_fixed_hsr.sh` |
| ✓ | ✗ | `configs/table2/htstep_osec_zs.sh` | `configs/table2/ego4dgs_osec_zs.sh` |
| ✓ | ✓ | `configs/table1/htstep_qwen25.sh` | `configs/table1/ego4dgs_qwen25.sh` |

The last row is the full method, the same run as the HSD Qwen2.5-VL-7B row of Table 1. If
you already ran it for Table 1, skip it here.

To run every cell on one GPU and print the table:

```bash
for ds in htstep ego4dgs; do
    bash configs/table2/${ds}_fixed_zs.sh
    bash configs/table2/${ds}_fixed_hsr.sh
    bash configs/table2/${ds}_osec_zs.sh
    bash configs/table1/${ds}_qwen25.sh        # OSEC + HSR, shared with Table 1
done
bash scripts/eval_table2.sh
```

Like the Table 1 launchers, each launcher accepts a video range (`START_IDX END_IDX`), so
every cell can be split across several GPUs; `scripts/eval_table2.sh` merges the parts.
Results go to `results/<dataset>/chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct/table2_<dataset>_<cell>/`.

## 6. Reproducing Table 3

Table 3 compares strategies for deciding when to run Hierarchical Step Refinement, with
Qwen2.5-VL-7B on HT-Step and Ego4D Goal-Step. Every row grounds the same precomputed events;
only the trigger changes:

- **NONE** never refines (zero-shot grounding only).
- **ALWAYS** refines every event. As in all HT-Step runs, HT-Step events whose zero-shot
  prediction is "None of the above" are not refined.
- **RANDOM** refines each event with probability 0.5 and is averaged over five seeds.
- **ENTROPY** refines when the entropy of the zero-shot distribution is at least η; this is
  the full method.
- **ORACLE** refines an event only when its zero-shot prediction is wrong according to the
  ground truth. It reads the annotations, so it is an upper bound, not an online method.

| Trigger | HT-Step launcher | Ego4D Goal-Step launcher |
|---|---|---|
| NONE | `configs/table2/htstep_osec_zs.sh` | `configs/table2/ego4dgs_osec_zs.sh` |
| ALWAYS | `configs/table3/htstep_always.sh` | `configs/table3/ego4dgs_always.sh` |
| RANDOM | `configs/table3/htstep_random.sh` | `configs/table3/ego4dgs_random.sh` |
| ENTROPY | `configs/table1/htstep_qwen25.sh` | `configs/table1/ego4dgs_qwen25.sh` |
| ORACLE | `configs/table3/htstep_oracle.sh` | `configs/table3/ego4dgs_oracle.sh` |

NONE is the same run as the "OSEC, no HSR" row of Table 2, and ENTROPY is the same run as the
HSD Qwen2.5-VL-7B row of Table 1; skip them if you already ran them.

To run every cell and print the table:

```bash
for ds in htstep ego4dgs; do
    bash configs/table2/${ds}_osec_zs.sh       # NONE, shared with Table 2
    bash configs/table3/${ds}_always.sh
    bash configs/table1/${ds}_qwen25.sh        # ENTROPY, shared with Tables 1 and 2
    bash configs/table3/${ds}_oracle.sh
done

# RANDOM: five seeds, each split into shards of 20 (HT-Step) and 4 (Ego4D) videos
for seed in 42 43 44 45 46; do
    for start in $(seq 0 20 580); do bash configs/table3/htstep_random.sh  $start $((start + 20)) $seed; done
    for start in $(seq 0 4 132);  do bash configs/table3/ego4dgs_random.sh $start $((start + 4))  $seed; done
done

bash scripts/eval_table3.sh
```

The RANDOM draws restart at the beginning of every launcher call, so the result depends on
how the videos are split. The shard sizes above are the ones we used. Each call loads the model
again, so in practice submit the shards as parallel jobs. `scripts/eval_table3.sh` averages the
seeds it finds. Results go to
`results/<dataset>/chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct/table3_<dataset>_<trigger>/`
(RANDOM adds a `seed_<SEED>/` level).

## 7. Reproducing Table 4

Table 4 studies two design choices of Hierarchical Step Refinement, with Qwen2.5-VL-7B on
HT-Step and Ego4D Goal-Step:

- **PSPW (parent-step prior weighting).** With it, each substep score is multiplied by the
  zero-shot probability of its parent step before the substeps are mapped back to steps
  (`--step_to_substep_reweighting`).
- **Agg (aggregation).** How the refined score of the predicted step is computed from its
  substeps. The substep scores of the event are turned into probabilities with a softmax;
  **Max** keeps the highest probability among the predicted step's substeps, **Sum** adds them
  up (`--refined_prediction_score_source softmax_weighted_substep_{max,sum}`).

Table 4 needs no extra GPU run. The full-method runs of Table 1 save, for every refined event,
the substep scores and the parent-step probabilities, so all four variants are recomputed from
those outputs:

```bash
# 1. Full-method Qwen2.5-VL-7B runs (skip them if you already ran them for Tables 1–3)
bash configs/table1/htstep_qwen25.sh
bash configs/table1/ego4dgs_qwen25.sh

# 2. Re-score both runs under the four variants and print the table (CPU only)
bash scripts/table4.sh
```

`scripts/table4.sh` runs `tools/rescore_table4_htstep.py` and `tools/rescore_table4_ego4dgs.py`
on the two runs. Each variant is written, with its predictions and metrics, to
`results/<dataset>/chunk_step_classifier/Qwen__Qwen2.5-VL-7B-Instruct/table1_<dataset>_qwen25/posthoc_score_variants/reweight_<true|false>__score_softmax_weighted_substep_<sum|max>/`.
The tools also write two further score variants that are not part of Table 4. For HT-Step,
the script prints the average over the five tIoU thresholds and, in parentheses, the average
of the three thresholds shown.

## 8. Citation

```bibtex
@inproceedings{zhou2027hsd,
  title     = {Hierarchical Step Decomposition for Training-free Online Video Step Grounding},
  author    = {Zhou, Long and Zanella, Luca and Rota, Paolo and Mancini, Massimiliano and Ricci, Elisa},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

**License.** The code is released under the [MIT License](LICENSE). Code adapted from other
projects keeps its original notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The datasets and the assets derived from them follow the license of their source dataset:
HT-Step CC-BY-NC 4.0, and Ego4D under the Ego4D license.

**Acknowledgements.**
- The HT-Step evaluation follows the [official HT-Step evaluator](https://github.com/facebookresearch/htstep)
  (MIT).
- The Ego4D canonical step map comes from [BaGLM](https://github.com/lucazanella/baglm), and
  the Ego4D step headlines from NaSVA.
