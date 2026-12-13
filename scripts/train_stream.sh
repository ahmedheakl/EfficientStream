#!/usr/bin/env bash
# Stage 0, streaming training (training/stream_train.py): a Qwen base model -> the streaming checkpoint that Stage 1 starts
# from ($ES_TRAIN_OUT/<size>/stream/final, the default ES_BASE_<size>).
#   data   the 1,039,843 records of the released runs (data/train/stream_refs.jsonl.gz), rebuilt from the OneStreamer-1M
#          annotations and the media under $ES_TRAIN_MEDIA (training/README.md, "Stage 0 media"); first lists, per package,
#          the media still missing ($ES_TRAIN_DATA/stream/missing.txt). The records are shared by the three sizes.
#   train  one pass, 192 windows per optimizer step; resumable from $ES_TRAIN_OUT/<size>/stream/last (rerun the command)
# Bases: Qwen/Qwen3-VL-4B-Instruct, Qwen/Qwen3.5-2B, Qwen/Qwen3.5-0.8B at the revisions below. GPUs: $GPUS on this node
# (default: every GPU nvidia-smi lists); several nodes: NNODES, NODE_RANK, MASTER_ADDR, the same command on every node.
# The total GPU count must divide 192.
# usage: scripts/train_stream.sh <4b|2b|0.8b> [data|train|all]       (default all)
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
SIZE=$1 STEP=${2:-all}
case $SIZE in
  4b)   REPO=Qwen/Qwen3-VL-4B-Instruct REV=ebb281ec70b05090aa6165b016eac8ec08e71b17 PY=$PY_4B PORT=29930 ;;
  2b)   REPO=Qwen/Qwen3.5-2B REV=15852e8c16360a2fea060d615a32b45270f8a8fc PY=$PY_SMALL PORT=29931 ;;
  0.8b) REPO=Qwen/Qwen3.5-0.8B REV=2fc06364715b967f1860aea9cf38778875588b17 PY=$PY_SMALL PORT=29932 ;;
  *) echo "size: 4b, 2b or 0.8b"; exit 1 ;;
esac
T=$ES_REPO/training D=$ES_TRAIN_DATA/stream O=$ES_TRAIN_OUT/$SIZE/stream B=$ES_TRAIN_DATA/base/${REPO#*/}
REFS=$ES_REPO/data/train/stream_refs.jsonl.gz
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $D $O

if [ $STEP = data ] || [ $STEP = all ]; then
  $PY -c "from huggingface_hub import snapshot_download as s; s('MCG-NJU/OneStreamer-1M', repo_type='dataset', \
    revision='afcc823bf02723eb1b85216cedcb1b9cc84fba7f', allow_patterns=['*/*/*/*.jsonl'], local_dir='$ES_ONESTREAMER_1M')"
  $PY $T/stream_data.py media --refs $REFS --media $ES_TRAIN_MEDIA --missing $D/missing.txt
  [ -s $D/records.jsonl ] || $PY $T/stream_data.py records --refs $REFS --annotations $ES_ONESTREAMER_1M --media $ES_TRAIN_MEDIA \
    --out $D/records.jsonl
fi

if [ $STEP = train ] || [ $STEP = all ]; then
  [ -s $D/records.jsonl ] || { echo "missing $D/records.jsonl: run the data step"; exit 1; }
  $PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', revision='$REV', local_dir='$B')"
  read -r -a G <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]}") $PY -m torch.distributed.run --nnodes ${NNODES:-1} --node_rank ${NODE_RANK:-0} \
    --master_addr ${MASTER_ADDR:-127.0.0.1} --master_port $PORT --nproc_per_node ${#G[@]} \
    $T/stream_train.py --model $B --records $D/records.jsonl --out $O
fi
