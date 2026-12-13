"""Runs the OneStreamer harness's run_script/worker.py, unchanged, for one shard of a manifest, with EfficientStream's
inference installed first: the KV-cached caption stream (kv_caption_session.py) and the retrieval of earlier frames at
the question (frame_retrieval.py). scripts/eval_4b.sh runs it for OVO-Bench, StreamingBench and ODV-Bench.
usage: run_worker.py <harness Eval dir> <manifest.json> <shard> --phase <memory|answer|all>"""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ev = sys.argv[1]
worker = ev + "/run_script/worker.py"
sys.argv = [worker] + sys.argv[2:]
sys.path.insert(0, ev + "/run_script")              # "python worker.py" puts the script's directory first; so do we
sys.path[:0] = [ev + "/Proactive_Eval/OneStreamer/src", ev + "/Proactive_Eval", HERE]
import kv_caption_session  # noqa: E402
kv_caption_session.install()
import frame_retrieval  # noqa: E402
frame_retrieval.install()
runpy.run_path(worker, run_name="__main__")
