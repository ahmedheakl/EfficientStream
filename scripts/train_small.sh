#!/usr/bin/env bash
# EfficientStream-2B / -0.8B from a streaming Qwen3.5 base ($ES_BASE_2B / $ES_BASE_0P8B), with the settings of the released
# runs (training/README.md). The records are the 4B's (by default the released runs' records, data/train): run
# scripts/train_4b.sh data first.
#   stage1  base + LoRA (also on the Gated DeltaNet projections) on the 3,000 Stage-1 records: 94 steps on 4 GPUs
#                                                                                            -> $ES_TRAIN_OUT/<size>/stage1
#   round1  Stage 1's sampled rollouts on the 3,000 records, their corrections + the 599 ViSpeak records, the onset
#           answers listed; 113 steps on 4 GPUs from Stage 1, anchored to it with weight 2, onset answers weighted x2,
#           training seed 2                                                                   -> $ES_TRAIN_OUT/<size>/round1
# round1/merged is the released checkpoint. GPUs: $GPUS (default: every GPU nvidia-smi lists); rollout shards run 3 per GPU.
# usage: scripts/train_small.sh <2b|0.8b> [stage1|round1|all]       (default all)
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
SIZE=$1 STEP=${2:-all}
case $SIZE in 2b) BASE=$ES_BASE_2B PORT=29912 ;; 0.8b) BASE=$ES_BASE_0P8B PORT=29913 ;; *) echo "size: 2b or 0.8b"; exit 1 ;; esac
T=$ES_REPO/training D=$ES_TRAIN_DATA O=$ES_TRAIN_OUT/$SIZE W=$ES_TRAIN_DATA/$SIZE
read -r -a G <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for f in $D/stage1/train.jsonl $D/vispeak/train.jsonl; do [ -s $f ] || { echo "missing $f: run scripts/train_4b.sh data"; exit 1; }; done
mkdir -p $O $W

train() {   # <train.py arguments>: 4 GPUs
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]:0:4}") $PY_SMALL -m torch.distributed.run --nproc_per_node 4 --master_port $PORT \
    $T/train.py "$@"
}

if [ $STEP = stage1 ] || [ $STEP = all ]; then
  train --stage stage1 --model $BASE --records $D/stage1/train.jsonl --out $O/stage1
fi

if [ $STEP = round1 ] || [ $STEP = all ]; then
  n=$((3 * ${#G[@]})) pids=()
  mkdir -p $W/round1_rollouts
  for k in $(seq 0 $((n - 1))); do                 # sampled, seeds by record (shards change nothing)
    CUDA_VISIBLE_DEVICES=${G[$((k % ${#G[@]}))]} $PY_SMALL $T/rollout.py --model $O/stage1/merged --records $D/stage1/train.jsonl \
      --out $W/round1_rollouts --shard $k --nshards $n > $W/round1_rollouts.s$k.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  [ "$(cat $W/round1_rollouts/rollout_*.jsonl | wc -l)" -ge 3000 ] || { echo "rollouts incomplete"; exit 1; }
  $PY_SMALL $T/correct.py corrections --records $D/stage1/train.jsonl --rollouts $W/round1_rollouts --out $W/round1_corrections.jsonl
  cat $W/round1_corrections.jsonl $D/vispeak/train.jsonl > $W/round1_records.jsonl
  $PY_SMALL $T/correct.py onset --records $W/round1_records.jsonl --out $W/round1.jsonl
  train --stage round --model $O/stage1/merged --records $W/round1.jsonl --out $O/round1 --anchor_weight 2 --onset_weight 2 --seed 2
fi
