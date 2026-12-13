#!/usr/bin/env bash
# EfficientStream-0.8B / -2B on OVO-Bench, StreamingBench, StreamBench and TwinPast (ODV-Bench: scripts/eval_odv_small.sh).
# The streaming loop (efficientstream/qwen35/stream_eval.py): an 8 s KV window at 4 fps, frames capped at 640x360 with the newest
# second at source pixels, retrieval of up to 32 stored seconds by MobileCLIP2-S0 similarity + sharpness + recency with top-p 0.9,
# their stored KV read back at 4 bits (0.8B) / 8 bits (2B).
# usage: scripts/eval_small.sh <0.8b|2b> <gpu> [<gpu> ...]       one worker per GPU listed (list a GPU twice for two)
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
SIZE=$1; shift; GPUS=("$@")
case $SIZE in 0.8b) MODEL=$ES_MODELS/efficientstream-0.8b BITS=4 ;; 2b) MODEL=$ES_MODELS/efficientstream-2b BITS=8 ;; *) echo "size: 0.8b or 2b"; exit 1 ;; esac
O=$ES_WORK/qwen35/$SIZE; Q=$ES_REPO/data/questions; mkdir -p $O/logs $O/claims
if [ "${SMOKE:-0}" = 1 ]; then                    # two questions per benchmark, in their own output directory
  O=$ES_WORK/qwen35/smoke_$SIZE; mkdir -p $O/q $O/logs $O/claims
  for f in $Q/*.jsonl; do head -n 2 $f > $O/q/$(basename $f); done; Q=$O/q
fi
for c in $O/claims/*; do [[ ! -e $c || $c == *.done || -e $c.done ]] || rmdir $c; done 2>/dev/null   # shards a stopped run left unfinished
TASKS=$O/tasks; : > $TASKS
NS="ovosb:48 fwd:32 stb:32 tp:35"; [ "${SMOKE:-0}" = 1 ] && NS="ovosb:1 fwd:1 stb:1 tp:1"   # shards per part
for p in ovosb:ovo_rt_bw_and_streamingbench fwd:ovo_forward stb:streambench tp:twinpast; do
  IFS=: read part file <<< "$p"; ns=$(echo $NS | tr " " "\n" | grep "^$part:" | cut -d: -f2)
  for s in $(seq 0 $((ns - 1))); do echo "$part $Q/$file.jsonl $s $ns" >> $TASKS; done
done
lane() {   # one GPU: takes the next unclaimed shard until none is left; a finished shard is skipped on a rerun
  while read -r part q s ns; do
    [ -e $O/claims/$part.$s.done ] && continue
    mkdir $O/claims/$part.$s 2>/dev/null || continue
    if CUDA_VISIBLE_DEVICES=$1 TOKENIZERS_PARALLELISM=false $PY_SMALL -u $ES_REPO/efficientstream/qwen35/stream_eval.py $q $s $ns $O/run_${part}_s$s \
         --model $MODEL --encoder $ES_ENCODER --store-bits $BITS > $O/logs/$part.s$s.log 2>&1 && grep -q "STREAM_EVAL_DONE $s\$" $O/logs/$part.s$s.log; then
      touch $O/claims/$part.$s.done
    else
      rmdir $O/claims/$part.$s; echo "failed: $part shard $s (log $O/logs/$part.s$s.log)"
    fi
  done < $TASKS
}
for g in "${GPUS[@]}"; do lane $g & sleep 5; done; wait
[ "$(ls $O/claims/*.done | wc -l)" -eq "$(wc -l < $TASKS)" ] || { echo "some shards failed; rerun the same command to finish them"; exit 1; }
# StreamBench: the Llama-3-8B judge (it samples, as StreamChat's script does)
python3 $ES_REPO/scoring/score.py judge-in-qwen35 $O/run $O/streambench.judge_in.jsonl
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY_4B $ES_REPO/scoring/judge_streambench.py $O/streambench.judge_in.jsonl $O/streambench.judged.jsonl
python3 $ES_REPO/scoring/score.py qwen35 $O/run > $O/scores.json
python3 $ES_REPO/scoring/score.py streambench $O/streambench.judged.jsonl > $O/streambench.json
cat $O/scores.json $O/streambench.json
