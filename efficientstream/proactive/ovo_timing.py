"""OVO-Timing with the KV-cached streaming session (ovot_session.py).

Runs the harness's own OVO-Timing driver (VLMEvalKit's Qwen3OVOTiming with the harness's protocol: 4 fps, 4 frames per
round, a 64-frame window, 224 px frames; sampled with temperature 0.7, top-p 0.8, top-k 20) with its StreamingSession
replaced by the KV-cached one, on the CRR, REC and SSR tasks. Each question is seeded with 42 + sample_id + --seed_offset;
the reported score is the mean of --seed_offset 0 and 1. Writes <out>/results_<shard>.jsonl, one line per question
(index, sample_id, task, and the harness's prediction JSON), and skips the questions already there.
Run from the OneStreamer harness's Eval/ directory (ONESTREAMER_EVAL), with ES_WORK and ES_DATA set (configs/paths.sh).
Score with scoring/proactive_score.py ovot.
usage: ovo_timing.py --model <checkpoint> --out <dir> [--seed_offset 0] [--shard k --nshards n] [--limit n]"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed_offset", type=int, default=0, help="seeds are 42 + sample_id + this (another sampling draw)")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="only the first n questions of this shard (0: all)")
args = ap.parse_args()

EVAL = Path(os.environ["ONESTREAMER_EVAL"])
sys.path[:0] = [str(EVAL / "VLMEvalKit"), str(EVAL / "run_script"), str(Path(__file__).parent)]
CACHE = Path(os.environ["ES_WORK"], "cache", "ovo_timing")      # VLMEvalKit's data root (LMUData): the dataset's TSV
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.update(LMUData=str(CACHE), PRED_FORMAT="tsv", OVOTIMING_MAX_NUM_FRAMES="64", OVOTIMING_STRICT="1",
                  OVOBENCH_ROOT=os.path.join(os.environ["ES_DATA"], "OVOBench_timing"))

from transformers import set_seed  # noqa: E402
import recipes  # noqa: E402
from vlmeval.dataset.ovo_timing import OVOTiming, validate_timing_prediction  # noqa: E402
from vlmeval.vlm.qwen3_ovotiming import Qwen3OVOTiming  # noqa: E402
import vlmeval.vlm.qwen3_ovotiming.inference_fast as harness_session  # noqa: E402
from ovot_session import KVStreamingSession  # noqa: E402

protocol = recipes.protocol({"bench": "ovo_timing"})
dataset = OVOTiming(fps=4, max_num_frames=64)
rows = [r for _, r in dataset.data.iterrows() if r["task"] in ("CRR", "REC", "SSR")]
rows = rows[args.shard::args.nshards]
if args.limit:
    rows = rows[:args.limit]

model = Qwen3OVOTiming(model_path=args.model, do_sample=True, **protocol)
model.verbose = True                    # the prediction JSON then also lists every round's raw answer (per_step)
harness_session.StreamingSession = KVStreamingSession

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
path = out / f"results_{args.shard:02d}.jsonl"
done = {json.loads(line)["index"] for line in open(path)} if path.exists() else set()
with open(path, "a") as f:
    for r in rows:
        if int(r["index"]) in done:
            continue
        set_seed(42 + int(r["sample_id"]) + args.seed_offset)
        pred = model.generate(dataset.build_prompt(r, video_llm=True), dataset=dataset.dataset_name)
        validate_timing_prediction(pred, r, dataset.expected_inference_config(r))
        record = dict(index=int(r["index"]), sample_id=int(r["sample_id"]), task=r["task"], prediction=pred)
        f.write(json.dumps(record) + "\n")
        f.flush()
print(f"OVO-Timing: {len(rows)} questions in {path}")
