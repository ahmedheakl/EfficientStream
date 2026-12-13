#!/usr/bin/env bash
# EfficientStream-<size> in proactive mode on OVO-Timing, OmniMMI-PA, ProactiveVQA and LiveProBench, with the KV-cached
# streaming sessions (efficientstream/proactive/sitecustomize.py).
# usage: scripts/eval_proactive.sh <4b|2b|0.8b> <gpu> [<gpu> ...]      SMOKE=1: a few questions per benchmark, to check the setup
# ProactiveVQA's judge (Qwen3-235B-A22B-FP8, served by vLLM) runs on JUDGE_GPUS (default: the GPUs given, after the answers).
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
SIZE=$1; shift; GPUS=("$@"); NG=${#GPUS[@]}
case $SIZE in
  4b)   BASE=$ES_MODELS/efficientstream-4b    PY=$PY_4B ;;
  2b)   BASE=$ES_MODELS/efficientstream-2b    PY=$PY_SMALL ;;
  0.8b) BASE=$ES_MODELS/efficientstream-0.8b  PY=$PY_SMALL ;;
  *) echo "size: 4b, 2b or 0.8b"; exit 1 ;;
esac
W=$ES_WORK/proactive/$SIZE; mkdir -p $W/logs
export TOKENIZERS_PARALLELISM=false PYTHONPATH=$ES_REPO/efficientstream/proactive   # its sitecustomize.py: the KV-cached session
LIM=(); [ "${SMOKE:-0}" = 1 ] && LIM=(--limit 2)
STAGES=" ${STAGES:-ovot omnimmi pvqa pvqa_judge lpb} "     # a subset reruns only those benchmarks
on() { [[ $STAGES == *" $1 "* ]]; }

# --- OVO-Timing: sampled decoding, two draws (seed offsets 0 and 1); the cell is their mean
on ovot && for seed in 0 1; do
  for k in $(seq 0 $((NG - 1))); do
    (cd $ONESTREAMER_EVAL && CUDA_VISIBLE_DEVICES=${GPUS[$k]} $PY $ES_REPO/efficientstream/proactive/ovo_timing.py --model $BASE \
       --seed_offset $seed --shard $k --nshards $NG --out $W/ovot_s$seed "${LIM[@]}" > $W/logs/ovot_s$seed.k$k.log 2>&1) &
  done; wait
done

# --- OmniMMI-PA and ProactiveVQA: the harness's queue on a copy of its Eval/ that names this model
E=$W/Eval; [ -d $E ] || cp -r $ONESTREAMER_EVAL $E
$PY - "$E/run_script/configs/models.json" "efficientstream-$SIZE" "$BASE" <<'PY'
import json, sys
f, name, path = sys.argv[1:]; m = json.load(open(f)); m[name] = path; json.dump(m, open(f, "w"), indent=2)
PY
G=$(IFS=,; echo "${GPUS[*]}")
on omnimmi && (cd $E && $PY run_script/eval_queue.py --model efficientstream-$SIZE --bench omnimmi --tasks pa --mode infer --run-id pa_kv \
   --output-dir $W/release --gpus $G --processes-per-gpu 1 --resume "${LIM[@]}" > $W/logs/omnimmi.log 2>&1)
on pvqa && (cd $E && $PY run_script/eval_queue.py --model efficientstream-$SIZE --bench proactivevideoqa --mode infer --run-id pvqa_kv \
   --output-dir $W/release --gpus $G --processes-per-gpu 1 --resume "${LIM[@]}" > $W/logs/pvqa.log 2>&1)
# the ProactiveVQA judge (the paper's: Qwen3-235B-A22B-FP8, thinking off), then the harness's judging and scores
if on pvqa_judge; then
JG=${JUDGE_GPUS:-$G}; PORT=${JUDGE_PORT:-8781}
(unset PYTHONPATH; VLLM_USE_DEEP_GEMM=0 CUDA_VISIBLE_DEVICES=$JG ${PY_VLLM:-python} -m vllm.entrypoints.openai.api_server \
   --model ${PVQA_JUDGE:-Qwen/Qwen3-235B-A22B-FP8} --served-model-name judge-235b --tensor-parallel-size $(echo $JG | tr ',' '\n' | wc -l) \
   --max-model-len 32768 --gpu-memory-utilization 0.9 --port $PORT --default-chat-template-kwargs '{"enable_thinking": false}' > $W/logs/judge_server.log 2>&1) &
SRV=$!
until curl -s localhost:$PORT/v1/models > /dev/null; do sleep 30; kill -0 $SRV || { echo "judge server failed: $W/logs/judge_server.log"; exit 1; }; done
(cd $E && unset PYTHONPATH && JUDGE_API_KEY=local $PY run_script/eval_queue.py --model efficientstream-$SIZE \
   --bench proactivevideoqa --mode judge --run-id pvqa_kv --output-dir $W/release --judge-output-dir $W/judge --judge-model judge-235b \
   --judge-api-base http://localhost:$PORT/v1 --judge-workers 32 > $W/logs/pvqa_judge.log 2>&1)
kill $SRV
fi

# --- LiveProBench: the official harness (LIVEPROBENCH_SRC at 116f228), 2 frames per 1 s chunk, greedy
LPB_ARGS=(--model efficientstream --checkpoint $BASE --model-name efficientstream-$SIZE --layout test
          --suite first_event,window_response,long_report,immediate_response,dedup_counting
          --data-root $ES_DATA/LiveProBench/download --media-root $ES_DATA/LiveProBench/video_chunks --frames-per-chunk 2
          --frame-max-side 0 --max-tokens 256 --temperature 0 --context-window 30 --results-dir $W/lpb --resume --no-progress)
[ "${SMOKE:-0}" = 1 ] && LPB_ARGS+=(--limit 1)
if on lpb; then
for k in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$k]} $PY $ES_REPO/efficientstream/proactive/lpb/run_lpb.py --shard $k --nshards $NG -- \
    "${LPB_ARGS[@]}" --run-name full_a_s${k}of$NG > $W/logs/lpb.k$k.log 2>&1 &
done; wait
$PY -I $LIVEPROBENCH_SRC/score.py $W/lpb/efficientstream-$SIZE/full_a_s*of$NG/predictions.jsonl --summary-out $W/lpb/summary.json > $W/logs/lpb_score.log
fi

S=$ES_REPO/scoring/proactive_score.py
{ on ovot       && { echo "OVO-Timing";   python3 $S ovot $W/ovot_s0 $W/ovot_s1; }
  on omnimmi    && { echo "OmniMMI-PA";   python3 $S omnimmi $W/release/efficientstream-$SIZE/omnimmi/pa_kv; }
  on pvqa_judge && { echo "ProactiveVQA"; python3 $S pvqa $W/judge; }
  on lpb        && { echo "LiveProBench"; python3 -c "import json; print(round(100 * json.load(open('$W/lpb/summary.json'))['headline']['avg'], 2))"; }
  true; } | tee $W/scores.txt
