#!/usr/bin/env bash
# EfficientStream-0.8B / -2B on ODV-Bench: all 6,348 questions (4 fps, up to 4,096 frames, 200,704 pixels per frame, greedy).
# usage: scripts/eval_odv_small.sh <0.8b|2b> <gpu> [<gpu> ...]          SMOKE=1: two questions, to check the setup
set -euo pipefail
source "$(dirname "$0")/../configs/paths.sh"
SIZE=$1; shift; G=$(IFS=,; echo "$*")
case $SIZE in 0.8b|2b) BASE=$ES_MODELS/efficientstream-$SIZE ;; *) echo "size: 0.8b or 2b"; exit 1 ;; esac
W=$ES_WORK/odv/$SIZE; mkdir -p $W; E=$W/Eval; [ -d $E ] || cp -r $ONESTREAMER_EVAL $E
$PY_SMALL - "$E/run_script/configs" "efficientstream-$SIZE" "$BASE" "$ES_DATA/ODVBench" <<'PY'
import json, sys
c, name, path, data = sys.argv[1:]
m = json.load(open(f"{c}/models.json")); m[name] = path; json.dump(m, open(f"{c}/models.json", "w"), indent=2)
p = json.load(open(f"{c}/paths.json")); p["odvbench"] = data; json.dump(p, open(f"{c}/paths.json", "w"), indent=2)
PY
LIM=(); [ "${SMOKE:-0}" = 1 ] && LIM=(--limit 2)
(cd $E && TOKENIZERS_PARALLELISM=false $PY_SMALL run_script/eval_queue.py --model efficientstream-$SIZE --bench odvbench --mode all \
   --run-id odv --output-dir $W/pred --judge-output-dir $W/score --gpus $G --processes-per-gpu 1 --resume "${LIM[@]}" > $W/odv.log 2>&1)
python3 -c "import json, glob; s = json.load(open(glob.glob('$W/score/**/summary.json', recursive=True)[0])); print('ODV-Bench', round(100 * s['benchmarks'][0]['metrics']['accuracy'], 2))" | tee $W/scores.txt
