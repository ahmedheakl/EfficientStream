# Evaluation

Four scripts reproduce the results table, and the files in this folder score what they produce. Each script takes GPU ids
as arguments, resumes where it left off when run again, and writes its scores under `ES_WORK`.

| Script | Models | Benchmarks |
|---|---|---|
| `scripts/eval_4b.sh` | 4B | OVO-Bench, StreamingBench, StreamBench, ODV-Bench, TwinPast |
| `scripts/eval_small.sh` | 2B, 0.8B | OVO-Bench, StreamingBench, StreamBench, TwinPast |
| `scripts/eval_odv_small.sh` | 2B, 0.8B | ODV-Bench |
| `scripts/eval_proactive.sh` | 4B, 2B, 0.8B | OVO-Timing, OmniMMI-PA, ProactiveVQA, LiveProBench |

## 1. Install

The 4B runs on transformers 4.57.6 and the Qwen3.5 models on 5.14.1, so they need separate environments. The vLLM
environment serves only the ProactiveVQA judge.

| Environment | Requirements | Python | Variable in `configs/paths.sh` |
|---|---|---|---|
| 4B | `requirements/4b.txt` and OneStreamer's `Eval/` requirements | 3.10 | `PY_4B` |
| 2B and 0.8B | `requirements/small.txt` | 3.12 | `PY_SMALL` |
| Judge | `requirements/judges.txt` | any | `PY_VLLM` |

## 2. Download the models

```bash
hf download ahmedheakl/EfficientStream-4B   --local-dir $ES_MODELS/efficientstream-4b
hf download ahmedheakl/EfficientStream-2B   --local-dir $ES_MODELS/efficientstream-2b
hf download ahmedheakl/EfficientStream-0.8B --local-dir $ES_MODELS/efficientstream-0.8b
hf download timm/MobileCLIP2-S0-OpenCLIP    --local-dir $ES_MODELS/mobileclip2-s0     # the frame index for retrieval
```

The StreamBench judge (`NousResearch/Meta-Llama-3-8B-Instruct`) and the ProactiveVQA judge (`Qwen/Qwen3-235B-A22B-FP8`)
download on first use. Set `STREAMBENCH_JUDGE` or `PVQA_JUDGE` to use local copies.

## 3. Get the benchmark code

The loaders and scorers of the benchmarks come from three public repositories, used unchanged.

```bash
git clone https://github.com/MCG-NJU/OneStreamer                                           # ONESTREAMER_EVAL=.../OneStreamer/Eval
git clone https://github.com/Yh1zzzzzzz/TwinPast_code && git -C TwinPast_code checkout b20e5e5  # TWINPAST_CODE
git clone https://github.com/v0yager33/LiveProBench && git -C LiveProBench checkout 116f228     # LIVEPROBENCH_SRC=.../LiveProBench/src
```

Each script works on its own copy of OneStreamer's `Eval/` and writes the model and data paths into that copy, so the
clone stays unchanged. OmniMMI and ProactiveVQA take their data paths from the clone's `run_script/configs/paths.json`,
so set those two entries there once.

## 4. Lay out the data

The question files in `data/` name their videos relative to `ES_DATA`, so the folders need these names.

```
$ES_DATA/
  OVOBench/src_videos/          OVO-Bench for the 2B and 0.8B
  OVOBench/chunked_videos/      OVO-Bench for the 4B
  StreamingBench/videos/Real-Time Visual Understanding/
  StreamBench/videos/
  TwinPast/                     data.jsonl and videos/
  ODVBench/
  OVOBench_timing/              OVO-Timing
  LiveProBench/download/        LiveProBench annotations
  LiveProBench/video_chunks/    LiveProBench videos
```

## 5. Set the paths

```bash
cp configs/paths.example.sh configs/paths.sh
```

Then set `ES_DATA`, `ES_WORK` (outputs, caches and logs), `ES_MODELS`, the three code paths from step 3 and the three
Python environments from step 1.

## 6. Check the setup

`SMOKE=1` runs two questions per benchmark, to catch a wrong path before a full run.

```bash
SMOKE=1 scripts/eval_4b.sh 0
SMOKE=1 scripts/eval_small.sh 0.8b 0
SMOKE=1 scripts/eval_odv_small.sh 0.8b 0
SMOKE=1 STAGES="ovot omnimmi pvqa lpb" scripts/eval_proactive.sh 0.8b 0    # leaves out the 235B judge
```

## 7. Run

```bash
scripts/eval_4b.sh 0 1 2 3
scripts/eval_small.sh 2b 0 1 2 3                  # or 0.8b
scripts/eval_odv_small.sh 2b 0 1 2 3              # or 0.8b
scripts/eval_proactive.sh 4b 0 1 2 3              # or 2b, 0.8b
```

`eval_4b.sh` runs two workers per GPU. `eval_small.sh` runs one per GPU listed, so listing a GPU twice gives it two.
In `eval_proactive.sh`, `STAGES` picks a subset of `ovot omnimmi pvqa pvqa_judge lpb`, and the ProactiveVQA judge runs on
`JUDGE_GPUS` (the GPUs given, by default). The judge holds about 240 GB of FP8 weights, so those GPUs need that much
memory together, plus room for its cache.

## 8. Read the scores

| Script | Scores | Logs |
|---|---|---|
| `eval_4b.sh` | `$ES_WORK/4b/scores.txt` | `$ES_WORK/4b/logs/` |
| `eval_small.sh` | `$ES_WORK/qwen35/<size>/scores.json` and `streambench.json` | `$ES_WORK/qwen35/<size>/logs/` |
| `eval_odv_small.sh` | `$ES_WORK/odv/<size>/scores.txt` | `$ES_WORK/odv/<size>/odv.log` |
| `eval_proactive.sh` | `$ES_WORK/proactive/<size>/scores.txt` | `$ES_WORK/proactive/<size>/logs/` |

The [results table](../README.md#results) lists the paper's numbers. StreamBench and OVO-Timing sample their outputs, so a
rerun can move them by about 1%. The ProactiveVQA judge moves its score by about 0.1%.

## How each benchmark is scored

| Benchmark | Questions | Score | Scorer |
|---|---|---|---|
| OVO-Bench | 1,468 real-time and backward, 1,567 forward | Mean of the three groups, each the mean of its subtask accuracies | `score.py ovo`, `score.py qwen35` |
| StreamingBench | 2,495 real-time | Accuracy | `score.py mcq`, `score.py qwen35` |
| StreamBench | 1,838 open-ended | Llama-3-8B judge, mean over the six classes of the share judged correct | `judge_streambench.py`, `score.py streambench` |
| ODV-Bench | 1,500 for the 4B, 6,348 for the 2B and 0.8B | Accuracy | `score.py mcq`, the harness's summary |
| TwinPast | 700 branches in 350 pairs | Branch accuracy, with a missing answer counted wrong | `score.py twinpast`, `score.py qwen35` |
| OVO-Timing | CRR, REC and SSR | F1 at 2 s per task, averaged over tasks and over two sampling seeds | `proactive_score.py ovot` |
| OmniMMI-PA | proactive alerting | Share of clips whose first alert falls inside the annotated window | `proactive_score.py omnimmi` |
| ProactiveVQA | four domains | PAUC at ω = 0.5 from the Qwen3-235B judge, mean of the domains | `proactive_score.py pvqa` |
| LiveProBench | five suites | The official headline average | LiveProBench's `score.py` |

`score.py -h` and `proactive_score.py -h` print every command and the files it reads.

## Files

```
eval/score.py                 perception and memory scores
eval/judge_streambench.py     the StreamBench judge, StreamChat's script with Llama-3-8B-Instruct
eval/proactive_score.py       proactive scores
efficientstream/qwen3vl/      the 4B's streaming inference (run_worker.py, streambench_run.py, twinpast_run.py)
efficientstream/qwen35/       the 2B and 0.8B streaming inference (stream_eval.py)
efficientstream/proactive/    the proactive sessions, OVO-Timing and the LiveProBench adapter
data/questions/, data/tables/ the question files and prepared benchmark tables
```
