# Training

Three steps per size: Stage 0 turns a Qwen base model into a streaming model, then Stage 1 and the timing-correction
rounds fine-tune it with LoRA. Each fine-tuning step merges its adapter into a bfloat16 checkpoint (`<step>/merged`) that
the next step starts from.

```bash
cp configs/paths.example.sh configs/paths.sh   # set ES_TRAIN_*, ES_BASE_*, ES_ONESTREAMER_1M
scripts/train_stream.sh 4b all                 # Stage 0 (also 2b, 0.8b); the outputs are ES_BASE_4B, _2B, _0P8B
scripts/train_4b.sh all                        # data, Stage 1, round 1, round 2
scripts/train_small.sh 2b                      # Stage 1 and round 1, after the 4B's data step (also 0.8b)
```

The 4B runs in its environment (`requirements/4b.txt`), the small models in theirs (`requirements/small.txt`); both need
OneStreamer's evaluation code (`ONESTREAMER_EVAL`) for the prompts, frame resizing and chat rendering.

## Steps

**Stage 0** (`stream_train.py`), from Qwen3-VL-4B-Instruct, Qwen3.5-2B or Qwen3.5-0.8B: the model learns the per-second
streaming protocol (a state token or an output every second) on 1,039,843 records, one 32-second window each.

**EfficientStream-4B** (`train_4b.sh`), from `ES_BASE_4B`:

1. **Stage 1.** LoRA on 3,000 proactive records (`train.py --stage stage1`), 94 steps on 8 GPUs.
2. **Round 1.** Stage 1 streams the records (`rollout.py`) and its mistimed answers become corrections (`correct.py`).
   Trained from Stage 1 with 599 ViSpeak records, the other quiet seconds held at Stage 1 by a KL anchor
   (`train.py --stage round`), 113 steps on 8 GPUs.
3. **Round 2.** The same from round 1 on 773 new records (`build_round2.py`), streamed greedily: steps 1–25 of a 75-step
   schedule on 4 GPUs. `round2/merged` is EfficientStream-4B.

**EfficientStream-2B / -0.8B** (`train_small.sh`), from `ES_BASE_2B` / `ES_BASE_0P8B`, on the 4B's records: Stage 1
(94 steps on 4 GPUs), then round 1 from Stage 1's sampled rollouts with the ViSpeak records
(`--anchor_weight 2 --onset_weight 2 --seed 2`, 113 steps on 4 GPUs). `round1/merged` is the released model.

## Settings

| | Stage 0 | Stage 1 and rounds |
|---|---|---|
| Trained | language model and vision projector, 5 added state tokens | LoRA r 64, alpha 128 on q/k/v/o, gate/up/down (2B / 0.8B: and the Gated DeltaNet projections) |
| Batch | 192 windows per step | 32 records per step |
| Optimizer | AdamW (0.9, 0.999), LR 1e-5, cosine to 0 | AdamW (0.9, 0.95), LR 1e-4, cosine to 1e-5 |
| Sequence | up to 24,000 tokens | one record, up to 131,072 tokens; 4 frames per second, up to 224×224 |
| Precision | FSDP, float32 weights, bfloat16 compute | DDP, bfloat16 |
| Seed | 0 | 42 unless stated |

Both: one pass, 3% warm-up, no weight decay, gradient clipping 1.0, FlashAttention-2, activation checkpointing.

## Data

The released runs' record lists are in `data/train/` (`stream_refs.jsonl.gz` for Stage 0, the rest for fine-tuning); the
data steps rebuild the records from them, the [OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M)
annotations (revision `afcc823`) and the media under `ES_TRAIN_MEDIA`. The fine-tuning videos are fetched by
`train_4b.sh data`; Stage 0's media are downloaded by hand, at the paths in `stream_refs.jsonl.gz`
(`train_stream.sh <size> data` lists the missing ones). All are on Hugging Face:
[OneStreamer-Core](https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo),
[LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K),
[SA-1B](https://huggingface.co/datasets/Aber-r/SA-1B_backup),
[VideoMind](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset),
[LaSOT](https://huggingface.co/datasets/l-lt/LaSOT),
[GoT-10k](https://huggingface.co/datasets/jinyoungkim/GoT-10k),
[TimeLens-100K](https://huggingface.co/datasets/TencentARC/TimeLens-100K),
[Visual Genome](https://huggingface.co/datasets/BoyangZ/VisualGenome_VG_100K_1_and_2),
[COCO 2014](https://huggingface.co/datasets/NaiveDev/coco-2014-instance),
[TS_Retrieval](https://huggingface.co/datasets/Kefan22/TS_Retrieval),
[TR_Analysis](https://huggingface.co/datasets/Kefan22/TR_Analysis),
[TOI_Recognition](https://huggingface.co/datasets/Kefan22/TOI_Recognition),
[ViSpeak-Instruct](https://huggingface.co/datasets/fushh7/ViSpeak-Instruct),
[VST](https://huggingface.co/datasets/Catalan258/VST-Training-Data),
[Video-o3](https://huggingface.co/datasets/ZZQ987/Video-o3-Selfbuilt),
[COIN](https://huggingface.co/datasets/ttyue/COIN_Dataset),
[Social-IQ](https://huggingface.co/datasets/PediaMedAI/Social-IQ-Video),
[FunQA](https://huggingface.co/datasets/fesvhtr/FunQA),
[EgoExoLearn](https://huggingface.co/datasets/hyf015/EgoExoLearn).
Do not download TS_Retrieval's `test_video.zip` (ODV-Bench's test videos).
