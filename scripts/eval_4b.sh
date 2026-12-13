#!/usr/bin/env bash
# EfficientStream-4B on the perception and memory benchmarks: OVO-Bench, StreamingBench, StreamBench, ODV-Bench, TwinPast.
# Inference (efficientstream/qwen3vl): the KV-cached caption stream with contiguous positions after an eviction, and retrieval of
# earlier frames at the question (up to 32 frames by MobileCLIP2-S0 similarity + sharpness + recency, top-p 0.9).
# usage: scripts/eval_4b.sh <gpu> [<gpu> ...]          SMOKE=1: two questions per benchmark, to check the setup
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
GPUS=("$@"); NG=${#GPUS[@]}
MODEL=efficientstream-4b; MPATH=$ES_MODELS/efficientstream-4b
export TOKENIZERS_PARALLELISM=false
T=$ES_REPO/data/tables; W=$ES_WORK/4b; mkdir -p $W/trees $W/logs
LIM=(); [ "${SMOKE:-0}" = 1 ] && LIM=(--limit 2)

tree() {   # $1 name, $2 the TSV root OVO-Bench's key points at (its rows run as "ovobench"): a copy of the harness's Eval with our paths
  local E=$W/trees/$1/Eval
  [ -d $E ] || { mkdir -p $W/trees/$1; cp -r $ONESTREAMER_EVAL $E; }
  $PY_4B - "$E" "$2" "$MODEL" "$MPATH" <<'PY'
import json, os, sys
E, ovo, name, mpath = sys.argv[1:]
c = f"{E}/run_script/configs"
p = json.load(open(f"{c}/paths.json")); p["ovobench"] = ovo; p["streamingbench"] = os.path.dirname(ovo) + "/StreamingBench"
json.dump(p, open(f"{c}/paths.json", "w"), indent=2)
m = json.load(open(f"{c}/models.json")); m[name] = mpath; json.dump(m, open(f"{c}/models.json", "w"), indent=2)
PY
  echo $E
}
tables() {  # the prepared tables, their videos linked from ES_DATA (README, "Data")
  local R=$W/tables; mkdir -p $R
  for t in OVOBench OVOBench_full StreamingBench ODV_ovo; do mkdir -p $R/$t; cp $T/$t/* $R/$t/; done
  ln -sfn $ES_DATA/OVOBench/chunked_videos $R/OVOBench/chunked_videos; ln -sfn $ES_DATA/OVOBench/chunked_videos $R/OVOBench_full/chunked_videos
  ln -sfn $ES_DATA/StreamingBench/videos $R/StreamingBench/videos; ln -sfn $ES_DATA/ODVBench $R/ODV_ovo/videos
  echo $R
}
run() {     # $1 Eval tree, $2 bench, $3 run id, extra eval_queue options: prepare the manifest, one worker per shard, all phases
  local E=$1 B=$2 RUN=$3; shift 3
  $PY_4B $E/run_script/eval_queue.py --model $MODEL --bench $B --setting memory --run-id $RUN --output-dir $W/pred \
    --judge-output-dir $W/score --phase prepare --resume --gpus "$(seq -s, 0 $((NG * 2 - 1)))" "${LIM[@]}" "$@" > $W/logs/$RUN.prepare.log
  local MAN=$W/pred/$MODEL/$B/$RUN/memory/$B/manifest.json pids=() k=0
  local N=$($PY_4B -c "import json; print(len(json.load(open('$MAN'))['shards']))")
  for s in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$((s % NG))]} $PY_4B $ES_REPO/efficientstream/qwen3vl/run_worker.py $E $MAN $s --phase all \
      > $W/logs/$RUN.s$s.log 2>&1 & pids+=($!)
    k=$((k + 1)); [ $((k % (NG * 2))) = 0 ] && { wait "${pids[@]}"; pids=(); }      # two workers per GPU at a time
  done
  wait "${pids[@]}" 2>/dev/null || true
}
R=$(tables)
E_OVO=$(tree ovo $R/OVOBench); E_FULL=$(tree ovofull $R/OVOBench_full); E_ODV=$(tree odv $R/ODV_ovo)
run $E_OVO ovobench ovo                                                     # real-time + backward, 1,468
FWD=$(cat $R/OVOBench_full/forward_sample_ids.txt); [ "${SMOKE:-0}" = 1 ] && FWD=$(echo $FWD | cut -d, -f1-2)
run $E_FULL ovobench fwd --sample-ids "$FWD"                                 # forward, 1,567 test points
run $E_OVO streamingbench sb                                                # real-time, 2,495
run $E_ODV ovobench odv                                                     # ODV-Bench, the 1,500-question caption-memory table
# StreamBench (1,838 open-ended questions): the harness's pipeline through efficientstream/qwen3vl/streambench_run.py, then the judge
export OS_EVAL=$E_OVO                                                       # the harness tree whose models.json names the model
SN=$NG; SH=$(seq 0 $((NG - 1))); [ "${SMOKE:-0}" = 1 ] && { SN=600; SH=0; }        # smoke: one shard of a few questions
for s in $SH; do
  CUDA_VISIBLE_DEVICES=${GPUS[$((s % NG))]} $PY_4B $ES_REPO/efficientstream/qwen3vl/streambench_run.py run $MODEL $s $SN > $W/logs/stb.s$s.log 2>&1 &
done; wait
[ "${SMOKE:-0}" = 1 ] && export OS_STB_ALLOW_PARTIAL=1
$PY_4B $ES_REPO/efficientstream/qwen3vl/streambench_run.py judge-in $MODEL
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY_4B $ES_REPO/scoring/judge_streambench.py $ES_WORK/out/os_judge/os_stb_${MODEL}_memory_es4b.in.jsonl $W/streambench.judged.jsonl
# TwinPast (700 branches): the model captions each video up to the question itself, then answers with the same retrieval
TN=$NG; TS=$(seq 0 $((NG - 1))); [ "${SMOKE:-0}" = 1 ] && { TN=350; TS=349; }        # smoke: one shard of two branches
for s in $TS; do
  CUDA_VISIBLE_DEVICES=${GPUS[$((s % NG))]} $PY_4B $ES_REPO/efficientstream/qwen3vl/twinpast_run.py $MODEL es4b_twinpast $s $TN > $W/logs/tp.s$s.log 2>&1 &
done; wait
S=$ES_REPO/scoring/score.py
{ echo "OVO-Bench";      python3 $S ovo $W/pred/$MODEL/ovobench/ovo $W/pred/$MODEL/ovobench/fwd
  echo "StreamingBench"; python3 $S mcq $W/pred/$MODEL/streamingbench/sb
  echo "ODV-Bench";      python3 $S mcq $W/pred/$MODEL/ovobench/odv
  echo "StreamBench";    python3 $S streambench $W/streambench.judged.jsonl
  echo "TwinPast";       python3 $S twinpast "$ES_WORK/out/twinpast/es4b_twinpast.shard*.jsonl"; } | tee $W/scores.txt
