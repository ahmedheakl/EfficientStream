"""TwinPast (github.com/Yh1zzzzzzz/TwinPast_code at b20e5e5, TWINPAST_CODE; data TWINPAST_DATA) on the OneStreamer
harness's memory pipeline, as TwinPast's own adapter for it runs (adapters/eval_onestreamer/streaming_adapter.py): the
caption pass from 0 to the question time (the StreamingBench caption settings, 4 fps), the end-of-stream summary, the
hierarchical memory text for the question (12,000 tokens), the 16 recent frames at 1 fps at source pixels,
MEMORY_QA_SYSTEM, TwinPast's prompt (question, lettered options, "Answer with only the letter of the correct option."),
16 new tokens, and TwinPast's explicit_option readout. One difference from that adapter: the engine runs
flash_attention_2 (as the harness's own runner does) instead of sdpa. EfficientStream's KV-cached caption stream and frame retrieval are installed first, as in run_worker.py.

usage: twinpast_run.py <model> <name> <shard> <nshard>   (the model name as in the models.json of the harness tree
                                                          OS_EVAL, default ONESTREAMER_EVAL)
output: ES_WORK/out/twinpast/<name>.shard<k>.jsonl, one line per branch (scoring/score.py twinpast)."""
import json, os, sys, time
from pathlib import Path

ROOT = os.environ["ES_WORK"]
EVAL = os.environ.get("OS_EVAL") or os.environ["ONESTREAMER_EVAL"]
DATA = os.environ["TWINPAST_DATA"]                  # data.jsonl + videos/
sys.path.insert(0, f"{EVAL}/run_script")
sys.path.insert(1, os.environ["TWINPAST_CODE"] + "/src")


def jobs():
    from twinpast.data import load_dataset
    from twinpast.inputs import build_jobs
    return build_jobs(load_dataset(DATA))


def plan(js, nshard):
    """Longest first, dealt round-robin, so shards take about the same time."""
    js = sorted(js, key=lambda j: (-j["t_query"], j["job_id"]))
    return [js[i::nshard] for i in range(nshard)]


def main(model, name, shard, nshard):
    import common  # noqa: F401  (the harness's run_script/common.py: puts its source directories on sys.path)
    import frame_retrieval, kv_caption_session
    kv_caption_session.install()                           # before the harness imports below
    frame_retrieval.install()
    import recipes
    from common import MODELS
    from onestreamer.engine import OneStreamerEngine
    from onestreamer.schema import ExperimentConfig, Sample
    from onestreamer.cache import load_or_create_caption
    from onestreamer.memory import MemoryBank, MemoryEvent
    from onestreamer.prompts import MEMORY_QA_SYSTEM
    from onestreamer.video import read_recent_frames
    from twinpast.inputs import prompt
    from twinpast.answers import parse_answer
    p = recipes.protocol(dict(bench="streamingbench"))     # TwinPast's adapter reads configs/streamingbench.json's caption
    path = f"{ROOT}/out/twinpast/{name}.shard{shard}.jsonl"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["job_id"])
            except (json.JSONDecodeError, KeyError):
                pass                                       # a line cut off by a kill: the branch is asked again
        if not open(path, "rb").read().endswith(b"\n"):
            open(path, "a").write("\n")
    todo = [j for j in plan(jobs(), nshard)[shard] if j["job_id"] not in done]
    print(f"{name} shard {shard}/{nshard}: {len(todo)} to do, {len(done)} done", flush=True)
    if not todo:
        return
    engine = OneStreamerEngine(model_path=MODELS[model], dtype="bfloat16", attn_implementation="flash_attention_2",
                               min_pixels=3136, max_pixels=100352)
    cache = Path(f"{ROOT}/cache/twinpast/memory/{name}")
    config = ExperimentConfig(path=cache, models={model: MODELS[model]}, video_root=Path("/"), samples_path=cache,
                              cache_root=cache, caption=p["caption"], answer=p["answer"], variants=())
    with open(path, "a") as f:
        for j in todo:
            s = Sample.from_dict(dict(sample_id=j["job_id"], index=0, task="TwinPast", subtask="", video=j["video"], start=0.0,
                                      end=float(j["t_query"]), question=j["question"], options={}, answer="", answer_text="",
                                      eval_mode="substring_match"))
            caption, _, _ = load_or_create_caption(engine=engine, config=config, model_alias=model, sample=s,
                                                   video_path=Path(j["video"]), allow_create=True)
            bank = MemoryBank(MemoryEvent.from_dict(e) for e in caption["events"])
            text, meta = bank.render_with_budget("hierarchical", j["question"], engine.processor.tokenizer, 12000)
            frames = read_recent_frames(j["video"], 0.0, float(j["t_query"]), recent_frames=16, sample_fps=1.0)
            start = time.monotonic()
            response = engine.answer(MEMORY_QA_SYSTEM, text, frames, prompt(j), max_tokens=16, recent_resize_policy="source_pixels")
            f.write(json.dumps(dict(pair_id=j["pair_id"], branch=j["branch"], answer=parse_answer(response, j["options"], "explicit_option"),
                                    response=response, job_id=j["job_id"], t_query=j["t_query"], model=model, memory_meta=meta,
                                    caption_counts=caption["counts"], frame_times=[t for t, _ in frames],
                                    runtime_seconds=time.monotonic() - start, **engine.last_input_metrics)) + "\n")
            f.flush()
            print(f"finished {name} {j['job_id']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
