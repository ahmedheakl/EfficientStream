#!/usr/bin/env bash
# EfficientStream-4B from a streaming Qwen3-VL-4B base ($ES_BASE_4B), with the settings of the released run (training/README.md):
#   data    the annotations, the public videos and the records; shared with train_small.sh. By default the released runs'
#           records (data/train): the Stage-1 selection (3,000 + 200 for evaluation), the 599 ViSpeak records and the 773
#           round-2 records. SELECT=rule draws them anew with the selection rule instead (select_stage1.py,
#           select_vispeak.py, a 13,000-record round-2 pool for build_round2.py).
#   stage1  base + LoRA on the 3,000 records: 94 steps on 8 GPUs                                    -> $ES_TRAIN_OUT/4b/stage1
#   round1  Stage 1's sampled rollouts on the 3,000 records, their corrections + the ViSpeak records (3,599);
#           113 steps on 8 GPUs from Stage 1, anchored to it (weight 1)                             -> $ES_TRAIN_OUT/4b/round1
#   round2  the round-2 records (773 in the released run); round 1's greedy rollouts, their corrections; steps 1-25 of a
#           75-step schedule on 4 GPUs from round 1, anchored to it                                 -> $ES_TRAIN_OUT/4b/round2
# Each step trains a LoRA on the previous step's merged bfloat16 weights and merges it (<step>/merged); round2/merged is
# the released checkpoint. GPUs: $GPUS (default: every GPU nvidia-smi lists); rollout shards run 3 per GPU.
# usage: [SELECT=rule] scripts/train_4b.sh [data|stage1|round1|round2|all]  (default all; each step needs the ones before it)
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
STEP=${1:-all} SELECT=${SELECT:-refs}
T=$ES_REPO/training D=$ES_TRAIN_DATA O=$ES_TRAIN_OUT/4b W=$ES_TRAIN_DATA/4b S=$ES_REPO/data/train
read -r -a G <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $D $O $W

prepare() {   # <selected jsonl> <out dir> <margin>: frames and records; records it cannot use are replaced by a new draw
  local sel=$1 dir=$2 margin=$3; shift 3          # the rest: the selection command, rerun with --exclude
  $PY_4B $T/prepare_frames.py $sel --data $D --out_dir $dir --model $ES_BASE_4B --margin $margin
  while [ -n "$*" ] && [ -s $dir/exclude.txt ]; do
    cat $dir/exclude.txt >> $dir/excluded_all.txt
    "$@" --exclude $dir/excluded_all.txt
    $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $sel
    $PY_4B $T/prepare_frames.py $sel --data $D --out_dir $dir --model $ES_BASE_4B --margin $margin
  done
}

select_records() {   # <out dir> <training records>: select_stage1.py, the videos, prepare_frames.py
  local dir=$1 n=$2
  mkdir -p $dir
  local cmd=($PY_4B $T/select_stage1.py --annotations $ES_ONESTREAMER_1M --media $ES_TRAIN_MEDIA --out $dir/selected.jsonl --train $n --held 200)
  "${cmd[@]}"
  $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $dir/selected.jsonl
  prepare $dir/selected.jsonl $dir 10 "${cmd[@]}"
}

rollouts() {   # <python> <model> <records> <out dir> [--greedy]: 3 shards per GPU, seeds by record (shards change nothing)
  local py=$1 model=$2 recs=$3 out=$4; shift 4
  local n=$((3 * ${#G[@]})) pids=()
  mkdir -p $out
  for k in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=${G[$((k % ${#G[@]}))]} $py $T/rollout.py --model $model --records $recs --out $out --shard $k --nshards $n "$@" \
      > $out/shard_$k.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  [ "$(cat $out/rollout_*.jsonl | wc -l)" -ge "$(wc -l < $recs)" ] || { echo "rollouts incomplete: $out"; exit 1; }
}

train() {   # <gpus> <port> <train.py arguments>
  local n=$1 port=$2; shift 2
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]:0:$n}") $PY_4B -m torch.distributed.run --nproc_per_node $n --master_port $port \
    $T/train.py "$@"
}

if [ $STEP = data ] || [ $STEP = all ]; then
  $PY_4B -c "from huggingface_hub import snapshot_download as s; s('MCG-NJU/OneStreamer-1M', repo_type='dataset', \
    revision='afcc823bf02723eb1b85216cedcb1b9cc84fba7f', allow_patterns=['Proactive_QA/*', 'Proactive_Interaction/*'], \
    local_dir='$ES_ONESTREAMER_1M')"
  mkdir -p $D/stage1 $D/vispeak
  if [ $SELECT = refs ]; then                     # the released runs' records
    $PY_4B $T/fetch_media.py packages --media $ES_TRAIN_MEDIA --only $S/stage1_refs.jsonl $S/vispeak_refs.jsonl $S/round2_4b_records.jsonl
    for x in stage1 vispeak; do
      $PY_4B $T/select_stage1.py --annotations $ES_ONESTREAMER_1M --media $ES_TRAIN_MEDIA --refs $S/${x}_refs.jsonl --out $D/$x/selected.jsonl
      $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $D/$x/selected.jsonl
      prepare $D/$x/selected.jsonl $D/$x 0       # ext_b as shipped
    done
    mkdir -p $D/round2_4b
    $PY_4B $T/fetch_media.py locate --media $ES_TRAIN_MEDIA --records $S/round2_4b_records.jsonl --out $D/round2_4b/selected.jsonl
    $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $D/round2_4b/selected.jsonl
    prepare $D/round2_4b/selected.jsonl $D/round2_4b 0
  else                                            # the selection rule
    $PY_4B $T/fetch_media.py packages --media $ES_TRAIN_MEDIA
    select_records $D/stage1 3000
    $PY_4B $T/select_vispeak.py --annotations $ES_ONESTREAMER_1M --media $ES_TRAIN_MEDIA --out $D/vispeak/selected.jsonl --seed 0
    $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $D/vispeak/selected.jsonl
    prepare $D/vispeak/selected.jsonl $D/vispeak 0
    select_records $D/pool 13000
    mkdir -p $D/vispeak_round2
    $PY_4B $T/select_vispeak.py --annotations $ES_ONESTREAMER_1M --media $ES_TRAIN_MEDIA --out $D/vispeak_round2/selected.jsonl \
      --seed 1 --exclude $D/vispeak/selected.jsonl
    $PY_4B $T/fetch_media.py files --media $ES_TRAIN_MEDIA --records $D/vispeak_round2/selected.jsonl
    prepare $D/vispeak_round2/selected.jsonl $D/vispeak_round2 0
    mkdir -p $D/round2_4b
    $PY_4B $T/build_round2.py records --pool $D/pool/train.jsonl --vispeak $D/vispeak_round2/train.jsonl \
      --used $D/stage1/train.jsonl $D/vispeak/train.jsonl --out $D/round2_4b/train.jsonl
  fi
  for f in $D/stage1/train.jsonl $D/vispeak/train.jsonl $D/round2_4b/train.jsonl; do echo "$f: $(wc -l < $f) records"; done
fi

if [ $STEP = stage1 ] || [ $STEP = all ]; then
  train 8 29752 --stage stage1 --model $ES_BASE_4B --records $D/stage1/train.jsonl --out $O/stage1
fi

if [ $STEP = round1 ] || [ $STEP = all ]; then
  rollouts $PY_4B $O/stage1/merged $D/stage1/train.jsonl $W/round1_rollouts
  $PY_4B $T/correct.py corrections --records $D/stage1/train.jsonl --rollouts $W/round1_rollouts --out $W/round1_corrections.jsonl
  cat $W/round1_corrections.jsonl $D/vispeak/train.jsonl > $W/round1.jsonl
  train 8 29788 --stage round --model $O/stage1/merged --records $W/round1.jsonl --out $O/round1
fi

if [ $STEP = round2 ] || [ $STEP = all ]; then
  rollouts $PY_4B $O/round1/merged $D/round2_4b/train.jsonl $W/round2_rollouts --greedy
  $PY_4B $T/correct.py corrections --records $D/round2_4b/train.jsonl --rollouts $W/round2_rollouts --out $W/round2_corrections.jsonl
  $PY_4B $T/build_round2.py train --records $W/round2_corrections.jsonl --out $W/round2.jsonl
  train 4 29874 --stage round --model $O/round1/merged --records $W/round2.jsonl --out $O/round2 --total_steps 75 --stop_step 25
fi
