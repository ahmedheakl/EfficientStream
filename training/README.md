# Training

The code that trained the three released checkpoints. Each step trains a LoRA adapter on the previous step's weights and
merges it into a bfloat16 checkpoint (`<step>/merged`), which the next step starts from.

## Pipeline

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

## Recipe (every step)

LoRA rank 64, alpha 128, dropout 0 on the language model's q/k/v/o and gate/up/down projections (4B: 252 modules, 132.1M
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
| `stage1_refs.jsonl` | 3,200 | the Stage-1 selection: 3,000 training + 200 evaluation records, as annotation ref, split, video (package, file, media offset), appended seconds and token count (`select_stage1.py --refs`) |
| `vispeak_refs.jsonl` | 599 | the ViSpeak records of round 1 (4B and small models), in the same form |
| `round2_4b_records.jsonl` | 773 | the 4B's round-2 records before the rollouts (561 alert, QA and ViSpeak records + 212 multi-occurrence records, with their built requests and trimmed timelines); `fetch_media.py locate` adds the videos |

`SELECT=rule scripts/train_4b.sh data` draws the records anew with the selection rule instead (`select_stage1.py`,
`select_vispeak.py`, and `build_round2.py records` on a 13,000-record pool). That is how the shipped sets were made, but it
does not give the same records: the released selection drew from an index of OneStreamer-1M whose videos resolved
in a mirror of these packages, and the round-2 pool was assembled in stages.

All public on Hugging Face:

- Annotations: [MCG-NJU/OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M) (`Proactive_QA`,
  `Proactive_Interaction`), revision `afcc823`.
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


## Files

| File | What it does |
|---|---|
| `data.py` | record format; how a record becomes a training sequence; which state turns are learned; labels |
| `train.py` | the trainer (Stage 1 and the rounds), then the merge |
| `merge.py` | LoRA merge into bfloat16, 5 GB shards, processor / tokenizer / chat template copied; rebuilds a merge from an adapter |
| `rollout.py` | rollouts through the release's KV-cached session, sampled or greedy |
| `correct.py` | corrections from rollouts; the onset answers of the small models' round |
| `build_round2.py` | the 4B's round-2 records and their corrections |
| `select_stage1.py`, `select_vispeak.py` | record selection from the public annotations (`--refs`: a shipped selection) |
| `fetch_media.py` | video resolution and lookup (`locate`), container durations, downloads |
| `prepare_frames.py` | video check, frame decoding, token counts |
