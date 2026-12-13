# Copy to configs/paths.sh and edit. Every script under scripts/ sources configs/paths.sh.
export ES_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ES_DATA=/path/to/datasets            # OVOBench/  StreamingBench/  StreamBench/  TwinPast/  ODVBench/  (see README, "Data")
export ES_WORK=/path/to/work                # outputs, caches and logs of every run
export ES_MODELS=/path/to/models            # the three checkpoints and the frame encoder (see README, "Models")
export ES_ENCODER=$ES_MODELS/mobileclip2-s0 # MobileCLIP2-S0, the frame index of the retrieval
export ONESTREAMER_EVAL=/path/to/OneStreamer/Eval      # github.com/MCG-NJU/OneStreamer, its Eval/ (the 4B pipeline and ODV-Bench)
export TWINPAST_CODE=/path/to/TwinPast_code            # github.com/Yh1zzzzzzz/TwinPast_code at b20e5e5
export TWINPAST_DATA=$ES_DATA/TwinPast                 # data.jsonl + videos/
export LIVEPROBENCH_SRC=/path/to/LiveProBench/src     # github.com/v0yager33/LiveProBench at 116f228, its src/
export STREAMBENCH_INDEX=$ES_REPO/data/streambench_index.jsonl
export STREAMBENCH_JUDGE=NousResearch/Meta-Llama-3-8B-Instruct   # or a local copy (the paper used snapshot 53346005)
# Python environments (see README, "Setup"): the 4B runs on transformers 4.57.6, the Qwen3.5 models on 5.14.1
export PY_4B=python
export PY_SMALL=python
export PY_VLLM=python                                  # the ProactiveVQA judge server (requirements/judges.txt)
# Training (training/README.md)
export ES_TRAIN_DATA=/path/to/train_data                # records, frames and rollouts
export ES_TRAIN_MEDIA=/path/to/train_media              # the downloaded video packages (several TB)
export ES_TRAIN_OUT=/path/to/train_out                  # checkpoints: 4b/{stage1,round1,round2}, 2b/..., 0.8b/...
export ES_ONESTREAMER_1M=$ES_TRAIN_DATA/OneStreamer-1M  # the annotations (the data step downloads revision afcc823)
export ES_BASE_4B=/path/to/stream-qwen3vl-4b            # the streaming Qwen3-VL-4B base of the 4B
export ES_BASE_2B=/path/to/stream-qwen3.5-2b            # the streaming Qwen3.5 bases of the small models
export ES_BASE_0P8B=/path/to/stream-qwen3.5-0.8b
