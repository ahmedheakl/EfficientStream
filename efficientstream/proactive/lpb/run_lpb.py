"""LiveProBench's official runner (src/run_eval.py of github.com/v0yager33/LiveProBench at 116f228) with EfficientStream
registered as `--model efficientstream` (efficientstream_lpb.py). The harness is not edited; two hooks are set at run time:
  * proactive_bench.models.REGISTRY["efficientstream"], also added to LOCAL_BACKENDS so the runner keeps one row in flight;
  * run_eval.gather_annotations: theirs, then only this shard's rows (every nshards-th from shard on, in their order).
Own options: --shard K --nshards N (default 0 of 1); LiveProBench's score.py merges the shards' predictions.jsonl files.
Everything after `--` goes to run_eval.py unchanged (see its --help). Code roots: LIVEPROBENCH_SRC (LiveProBench's src/)
and $ONESTREAMER_EVAL/VLMEvalKit.
usage: run_lpb.py --shard 0 --nshards 1 -- --model efficientstream --checkpoint <path> --model-name <tag> --suite <subtasks>
       --layout test --data-root <dataset dir> --media-root <video_chunks dir> --frames-per-chunk 2 --temperature 0
       --results-dir <dir> --run-name <name> --resume          (scripts/eval_proactive.sh gives the full argument list)"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LPB_SRC = os.environ.get("LIVEPROBENCH_SRC", "")
VLMEVALKIT = os.path.join(os.environ.get("ONESTREAMER_EVAL", ""), "VLMEvalKit")

own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
own.add_argument("--shard", type=int, default=0)
own.add_argument("--nshards", type=int, default=1)
args, rest = own.parse_known_args()
if rest[:1] == ["--"]:
    rest = rest[1:]
if not 0 <= args.shard < args.nshards:
    sys.exit(f"--shard {args.shard} is not in 0..{args.nshards - 1}")
for path in (LPB_SRC, VLMEVALKIT, HERE):
    if not os.path.isdir(path):
        sys.exit(f"missing code root {path}")
sys.path[:0] = [LPB_SRC, VLMEVALKIT, HERE]

import run_eval                                       # noqa: E402  their entry point (it puts its own src dir on sys.path)
from proactive_bench import models as lpb_models      # noqa: E402


def _factory(options):
    import efficientstream_lpb   # imported only for --model efficientstream
    return efficientstream_lpb.EfficientStreamLPB(checkpoint=options.checkpoint, generation=options.generation,
                                                  display_name=options.display_name, device=options.device)


lpb_models.REGISTRY["efficientstream"] = _factory
lpb_models.LOCAL_BACKENDS = lpb_models.LOCAL_BACKENDS | {"efficientstream"}
_gather = run_eval.gather_annotations


def gather_annotations(specs, limit=0):
    rows = _gather(specs, limit=limit)
    if args.nshards > 1:
        rows = [a for i, a in enumerate(rows) if i % args.nshards == args.shard]
        print(f"shard      : {args.shard} of {args.nshards}: {len(rows)} row(s)", flush=True)
    return rows


run_eval.gather_annotations = gather_annotations
sys.exit(run_eval.main(rest))
