# Training

Three steps per size. Stage 0 turns a Qwen base model into a streaming model; Stage 1 and the timing-correction rounds
fine-tune it. Each fine-tuning step trains a LoRA adapter on the previous step's weights and merges it into a bfloat16
checkpoint (`<step>/merged`), which the next step starts from.

## Pipeline

**Stage 0, streaming training** (`scripts/train_stream.sh <4b|2b|0.8b>`, `stream_train.py`), from
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
or [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B): the model learns the per-second streaming protocol (a state
token or an output every second) on 1,039,843 records, 969,843 OneStreamer-1M annotations with their media and 70,000
LLaVA-Video-178K conversations (`data/train/stream_refs.jsonl.gz`, `stream_data.py`). Each second is a user turn with its 4
frames as two time-tagged blocks and an assistant turn with `</Silence>`, `</Standby>`, or `</Response>`, `</Observe>`,
`</Summary>` and the text; a record trains one 32-second window (one with an output when it has one). Learned: every output,
every change of state and a seeded 15% of the unchanged states. The output, `<size>/stream/final`, is the `ES_BASE_<size>`
that Stage 1 starts from.

**EfficientStream-4B** (`scripts/train_4b.sh`), from a streaming Qwen3-VL-4B checkpoint (`ES_BASE_4B`):

1. **Data.** 3,000 Stage-1 records (plus 200 for evaluation) drawn from OneStreamer-1M's proactive records with one timed
   text request and at least 10 s of video after the record's end (`select_stage1.py`); 600 ViSpeak records
   (`select_vispeak.py`, 599 usable). Each record is decoded once at 4 fps, 4 frames per second, at most 224×224
   (`prepare_frames.py`), and extended by min(30 s, video left) of `</Silence>` seconds.
2. **Stage 1.** LoRA on the 3,000 records (`train.py --stage stage1`). 94 steps on 8 GPUs.
3. **Round 1.** Stage 1 streams the 3,000 records with the release sampler (`rollout.py`). Its answers become corrections
   (`correct.py corrections`): an answer at a labeled second or up to 2 s before it is right; 1–2 s after a label or 2–4 s
   before one gets no target; every other answer stays in the history and its decision token is trained to the labeled
   quiet state, at most 2 × max(1, labels) per record. With the 599 ViSpeak records (3,599 in all), `train.py --stage round`
   from Stage 1: the labeled answers and the corrections are learned; every other quiet second is held at Stage 1 by a KL
   anchor at its decision token. 113 steps on 8 GPUs.
4. **Round 2.** 773 records (`data/train/round2_4b_records.jsonl`, made by `build_round2.py records`): 561 alert, QA and
   ViSpeak records drawn from a fresh pool plus 212 multi-occurrence records. Round 1 streams them greedily; corrections as in round 1, minus the wrong answers after a
   record's first labeled answer on alert and multi-occurrence records (`build_round2.py train`). `train.py --stage round`
   from round 1 (anchored to round 1), `--total_steps 75 --stop_step 25`: steps 1–25 of a 75-step schedule on 4 GPUs.
   `round2/merged` is EfficientStream-4B.

**EfficientStream-2B / -0.8B** (`scripts/train_small.sh <2b|0.8b>`), from a streaming Qwen3.5 checkpoint of that size
(`ES_BASE_2B`, `ES_BASE_0P8B`), on the 4B's records:

1. **Stage 1.** LoRA, also on the Gated DeltaNet projections, on the 3,000 records. 94 steps on 4 GPUs.
2. **Round 1.** Stage 1's sampled rollouts on the 3,000 records, corrections as for the 4B, plus the 599 ViSpeak records. A
   record with a wrong answer before its first labeled answer lists that answer (`correct.py onset`). `train.py --stage round
   --anchor_weight 2 --onset_weight 2 --seed 2` from Stage 1: 113 steps on 4 GPUs. `round1/merged` is the released model.

## Recipe

**Stage 0.** All of the language model and the vision projector trained, the vision blocks frozen; five added state tokens.
One pass over the windows (shuffled with seed 0), 192 windows per optimizer step over all GPUs (one per GPU per micro-step,
gradients accumulated), AdamW (0.9, 0.999, no weight decay), peak LR 1e-5 with 3% linear warm-up and a cosine to 0,
gradient clipping 1.0. Sequences of at most 24,000 tokens; frames at most 100,352 pixels. The loss is the mean
cross-entropy over a window's learned tokens, averaged over the step's windows. float32 master weights with bfloat16
compute, FSDP sharded within a node and replicated across nodes, FlashAttention-2, activation checkpointing.

**Stage 1 and the rounds.** LoRA rank 64, alpha 128, dropout 0 on the language model's q/k/v/o and gate/up/down projections (4B: 252 modules, 132.1M
parameters; 2B / 0.8B: 186 modules with the Gated DeltaNet projections, 67.3M / 43.3M); everything else frozen. One pass,
32 records per optimizer step over all GPUs, AdamW (0.9, 0.95, eps 1e-8, no weight decay), gradient clipping 1.0, peak LR
1e-4 with max(1, int(0.03 · steps)) warm-up steps and a cosine to 1e-5, seed 42 unless stated. One whole record per
sequence (up to 131,072 tokens), bfloat16 weights, FlashAttention-2, activation checkpointing, DDP. The loss is one mean over
the step's learned tokens; in the rounds, each record adds anchor weight × its mean KL × its learned tokens. The GPU count
does not change what a step computes (up to floating-point summation order), and neither does the number of rollout shards
(each record is seeded by its line number).

## Commands

```bash
cp configs/paths.example.sh configs/paths.sh    # set the training paths (ES_TRAIN_*, ES_BASE_*, ES_ONESTREAMER_1M)
scripts/train_stream.sh 4b data                 # Stage 0: annotations, records (the media first: "Stage 0 media" below)
scripts/train_stream.sh 4b train                # then 2b, 0.8b; their outputs are ES_BASE_4B, ES_BASE_2B, ES_BASE_0P8B
scripts/train_4b.sh data                       # annotations, videos, records (CPU and network); SELECT=rule: draw anew
scripts/train_4b.sh stage1                     # then round1, round2 (or: all)
scripts/train_small.sh 2b                      # stage1 and round1 (needs the data step)
scripts/train_small.sh 0.8b
```

The 4B steps run in the 4B environment (`requirements/4b.txt`), the small models in theirs (`requirements/small.txt`); both
need OneStreamer's evaluation code (`ONESTREAMER_EVAL`), whose prompt, frame resizing and chat rendering the records use.

## Data

The released runs' records ship in `data/train/` (no frames or media; the data step rebuilds them from the public
annotations and videos):

| File | Rows | What |
|---|---|---|
| `stream_refs.jsonl.gz` | 1,039,843 | Stage 0's records in their order: annotation ref (or LLaVA-Video conversation ref and id), media path under `ES_TRAIN_MEDIA`, and for images, frame folders and clips of longer videos their kind, frame rate or offset (`stream_data.py records`) |
| `stage1_refs.jsonl` | 3,200 | the Stage-1 selection: 3,000 training + 200 evaluation records, as annotation ref, split, video (package, file, media offset), appended seconds and token count (`select_stage1.py --refs`) |
| `vispeak_refs.jsonl` | 599 | the ViSpeak records of round 1 (4B and small models), in the same form |
| `round2_4b_records.jsonl` | 773 | the 4B's round-2 records before the rollouts (561 alert, QA and ViSpeak records + 212 multi-occurrence records, with their built requests and trimmed timelines); `fetch_media.py locate` adds the videos |

`SELECT=rule scripts/train_4b.sh data` draws the records anew with the selection rule instead (`select_stage1.py`,
`select_vispeak.py`, and `build_round2.py records` on a 13,000-record pool). That is how the shipped sets were made, but it
does not give the same records: the released selection drew from an index of OneStreamer-1M whose videos resolved
in a mirror of these packages, and the round-2 pool was assembled in stages.

Fine-tuning data, all public on Hugging Face:

- Annotations: [MCG-NJU/OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M) (all of it
  for Stage 0; `Proactive_QA` and `Proactive_Interaction` for the fine-tuning), revision `afcc823`.
- Videos (`fetch_media.py`): [yyd7/OneStreamer-Core-SourceVideo](https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo),
  [ttyue/COIN_Dataset](https://huggingface.co/datasets/ttyue/COIN_Dataset),
  [lmms-lab/LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K),
  [TencentARC/TimeLens-100K](https://huggingface.co/datasets/TencentARC/TimeLens-100K),
  [yeliudev/VideoMind-Dataset](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset),
  [ZZQ987/Video-o3-Selfbuilt](https://huggingface.co/datasets/ZZQ987/Video-o3-Selfbuilt),
  [hyf015/EgoExoLearn](https://huggingface.co/datasets/hyf015/EgoExoLearn),
  [fushh7/ViSpeak-Instruct](https://huggingface.co/datasets/fushh7/ViSpeak-Instruct),
  [fesvhtr/FunQA](https://huggingface.co/datasets/fesvhtr/FunQA). OneStreamer-Core, COIN and EgoExoLearn videos are fetched
  one by one for the selected records; the other packages are downloaded as archives and unpacked (several TB).
- Stage-1 mix of the released run: OneStreamer-Core 1,899, LLaVA-Video 298, TimeLens 233, COIN 214, Video-o3 184,
  VideoMind 172.

### Stage 0 media

Stage 0 reads its media under `ES_TRAIN_MEDIA` as `<org>_<repo>/x/<folder>/...` (COIN: `ttyue_COIN_Dataset/videos/`).
`scripts/train_stream.sh <size> data` reports, per package, the media still missing. Records whose media were not in these
packages are not in the list, and neither are ODV-Bench's test videos (never download Kefan22/TS_Retrieval's
`test_video.zip`).

| Folder | Hugging Face dataset | What | Records |
|---|---|---|---|
| `yyd7_OneStreamer-Core/x/` | [yyd7/OneStreamer-Core-SourceVideo](https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo) | the tar parts, unpacked (the archive members' paths) | 292,121 |
| `lmms-lab_LLaVA-Video-178K/x/<subset>/` | [lmms-lab/LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) | the video archives of the 0_30_s, 30_60_s, 1_2_m and 2_3_m subsets; the `*_qa_processed.json` files in `lmms-lab_LLaVA-Video-178K/<subset>/` | 210,820 |
| `Aber-r_SA-1B_backup/x/sa1b/<tar>/` | [Aber-r/SA-1B_backup](https://huggingface.co/datasets/Aber-r/SA-1B_backup) | the images named by the records, from 64 tars | 87,842 |
| `yeliudev_VideoMind-Dataset/x/<subset>/` | [yeliudev/VideoMind-Dataset](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset) | `videos.tar.gz*` of didemo, qvhighlights, activitynet, internvid_vtime, tacos, youcook2 | 85,688 |
| `l-lt_LaSOT/x/lasot/` | [l-lt/LaSOT](https://huggingface.co/datasets/l-lt/LaSOT) | the zips (JPEG frame folders) | 80,725 |
| `jinyoungkim_GoT-10k/x/got10k/` | [jinyoungkim/GoT-10k](https://huggingface.co/datasets/jinyoungkim/GoT-10k) | `full_data.zip.part*` (JPEG frame folders) | 58,218 |
| `TencentARC_TimeLens-100K/x/video_shards/` | [TencentARC/TimeLens-100K](https://huggingface.co/datasets/TencentARC/TimeLens-100K) | the video shards | 52,004 |
| `BoyangZ_VisualGenome_VG_100K_1_and_2/x/vg/` | [BoyangZ/VisualGenome_VG_100K_1_and_2](https://huggingface.co/datasets/BoyangZ/VisualGenome_VG_100K_1_and_2) | `images.zip`, `images2.zip` | 43,208 |
| `NaiveDev_coco-2014-instance/x/coco_train2014/` | [NaiveDev/coco-2014-instance](https://huggingface.co/datasets/NaiveDev/coco-2014-instance) | the train2014 images named by the records (from the parquet files) | 43,140 |
| `Kefan22_TS_Retrieval/x/TS_Retrieval/` | [Kefan22/TS_Retrieval](https://huggingface.co/datasets/Kefan22/TS_Retrieval) (gated) | `train_video.zip` only | 22,387 |
| `fushh7_ViSpeak-Instruct/x/self_collected_data/` | [fushh7/ViSpeak-Instruct](https://huggingface.co/datasets/fushh7/ViSpeak-Instruct) | the `self_collected_data` zips | 13,535 |
| `Kefan22_TR_Analysis/x/TR_Analysis/` | [Kefan22/TR_Analysis](https://huggingface.co/datasets/Kefan22/TR_Analysis) (gated) | CAP-DATA and DADA-DATA (JPEG frame folders) | 13,081 |
| `Kefan22_TOI_Recognition/x/TOI_Recognition/` | [Kefan22/TOI_Recognition](https://huggingface.co/datasets/Kefan22/TOI_Recognition) (gated) | `videos.z*`, the `train_*` members | 11,677 |
| `Catalan258_VST-Training-Data/x/<subset>/` | [Catalan258/VST-Training-Data](https://huggingface.co/datasets/Catalan258/VST-Training-Data) | Grounded_VideoLLM, molmo2, longvila_videos, YouCook2 | 9,003 |
| `ZZQ987_Video-o3-Selfbuilt/x/video_o3/` | [ZZQ987/Video-o3-Selfbuilt](https://huggingface.co/datasets/ZZQ987/Video-o3-Selfbuilt) | `Video_o3_Selfbuilt.tar.part-*` | 5,853 |
| `ttyue_COIN_Dataset/videos/` | [ttyue/COIN_Dataset](https://huggingface.co/datasets/ttyue/COIN_Dataset) | `videos/` | 5,617 |
| `PediaMedAI_Social-IQ-Video/x/socialiq/` | [PediaMedAI/Social-IQ-Video](https://huggingface.co/datasets/PediaMedAI/Social-IQ-Video) | the videos | 2,012 |
| `fesvhtr_FunQA/x/funqa/` | [fesvhtr/FunQA](https://huggingface.co/datasets/fesvhtr/FunQA) | the `raw/` zips | 1,649 |
| `hyf015_EgoExoLearn/x/egoexolearn/` | [hyf015/EgoExoLearn](https://huggingface.co/datasets/hyf015/EgoExoLearn) | the videos | 1,263 |

## Files

| File | What it does |
|---|---|
| `stream_train.py` | Stage 0: how a record becomes a training window, and the trainer (`check`: a few windows on the CPU) |
| `stream_data.py` | Stage 0's records from `stream_refs.jsonl.gz` (`records`) and the media still missing (`media`) |
| `data.py` | record format; how a record becomes a training sequence; which state turns are learned; labels |
| `train.py` | the trainer (Stage 1 and the rounds), then the merge |
| `merge.py` | LoRA merge into bfloat16, 5 GB shards, processor / tokenizer / chat template copied; rebuilds a merge from an adapter |
| `rollout.py` | rollouts through the release's KV-cached session, sampled or greedy |
| `correct.py` | corrections from rollouts; the onset answers of the small models' round |
| `build_round2.py` | the 4B's round-2 records and their corrections |
| `select_stage1.py`, `select_vispeak.py` | record selection from the public annotations (`--refs`: a shipped selection) |
| `fetch_media.py` | video resolution and lookup (`locate`), container durations, downloads |
| `prepare_frames.py` | video check, frame decoding, token counts |
