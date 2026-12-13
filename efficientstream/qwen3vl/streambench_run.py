"""StreamBench (1,838 open-ended questions, STREAMBENCH_INDEX) through the OneStreamer evaluation harness.

The harness has no StreamBench loader, so this file is the adapter. Everything that produces an answer is the
harness's code, called as onestreamer/local_runner.py calls it for StreamingBench: the engine (OneStreamerEngine, same
arguments), the StreamingBench settings of recipes.protocol() (caption memory at 4 fps with a 128-frame context, one
update per second, 128 new tokens per update; 16 recent frames at 1 fps at source pixels; a 12,000-token memory
budget), the shared causal memory timeline per video (load_or_create_shared_caption: a video's memory is generated
once and each question reads what existed at its own time), the memory rendering (MemoryBank.render_with_budget), the
frame reader (read_recent_frames) and the answer (OneStreamerEngine.answer). EfficientStream's KV-cached caption stream
and frame retrieval are installed first, as in run_worker.py.

A question is asked as the harness asks one that is not multiple-choice: system prompt MEMORY_DIRECT_QA_SYSTEM and the
bare question text (build_question_text for an eval_mode other than mcq_letter). The one setting that differs from
the harness: the answer may be 128 new tokens long instead of 16 (MAX_NEW_TOKENS). Each question is asked on its own
(no earlier question or answer of the video in the prompt). 8 questions of 5 videos are annotated after the last frame
of their video: their time is set to the end of the video (rounded up to a whole second), where the harness's shared
timeline would otherwise raise.

The model name is looked up in run_script/configs/models.json of the harness tree OS_EVAL (default ONESTREAMER_EVAL).
usage: streambench_run.py run <model> <shard> <nshard>     one GPU process; resumable; a shard holds whole videos
       streambench_run.py judge-in <model>                  the judge input, once all 1,838 answers exist
                                                            (OS_STB_ALLOW_PARTIAL=1: the answers there are)
files (under ES_WORK): out/os_stb_<model>_memory_es4b.shard<i>.jsonl     one line per question: qid, pred, ...
                       cache/onestreamer/StreamBench/memory_es4b/        the memory timelines (the harness's cache files)
                       out/os_judge/os_stb_<model>_memory_es4b.in.jsonl  the judge input (scoring/judge_streambench.py)
"""
import glob, json, math, os, re, sys, time
from pathlib import Path

ROOT = os.environ["ES_WORK"]
EVAL = os.environ.get("OS_EVAL") or os.environ["ONESTREAMER_EVAL"]
INDEX = os.environ.get("STREAMBENCH_INDEX",
                       os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "streambench_index.jsonl"))
CACHE = f"{ROOT}/cache/onestreamer/StreamBench/memory_es4b"
MAX_NEW_TOKENS = 128
N = 1838
sys.path.insert(0, f"{EVAL}/run_script")


def run_name(model):
    return f"os_stb_{model}_memory_es4b"


def index():
    rows = [json.loads(l) for l in open(INDEX)]
    for g in rows:                                  # videos are named relative to ES_DATA
        if not os.path.isabs(g["video"]):
            g["video"] = os.path.join(os.environ["ES_DATA"], g["video"])
    assert len(rows) == N and len({g["qid"] for g in rows}) == N
    return rows


def plan(rows, nshard):
    """Question ids per shard: the harness's partitions() with its video grouping, so a video is in one shard."""
    import recipes
    return recipes.partitions([dict(sample_id=g["qid"], video=g["video"], start=0.0, cost=g["t"]) for g in rows], nshard, True)


def answers(model):
    out = {}
    for path in sorted(glob.glob(f"{ROOT}/out/{run_name(model)}.shard*.jsonl")):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a line cut off by a kill: the question is asked again
            out[r["qid"]] = r
    return out


def samples(rows, videos):
    """The harness's Sample for every question of the given videos, the question time capped at the end of the video."""
    from onestreamer.schema import Sample
    from onestreamer.video import probe_video
    last, out = {}, {}
    for i, g in enumerate(rows):
        if g["video"] not in videos:
            continue
        if g["video"] not in last:
            last[g["video"]] = float(math.ceil(probe_video(g["video"]).duration))
        out[g["qid"]] = Sample.from_dict(dict(
            sample_id=g["qid"], index=i, task="StreamBench", subtask=g["task"], video=g["video"], start=0.0,
            end=min(float(g["t"]), last[g["video"]]), question=g["question"], options={}, answer=g["answer"],
            answer_text=g["answer"], eval_mode="substring_match"))     # any mode but mcq_letter: the open-question path
    return out


def run(model, shard, nshard):
    import common  # noqa: F401  (the harness's run_script/common.py: puts its source directories on sys.path)
    import frame_retrieval, kv_caption_session
    kv_caption_session.install()                           # before the harness imports below
    frame_retrieval.install()
    import recipes
    from common import MODELS
    from onestreamer.engine import OneStreamerEngine
    from onestreamer.schema import ExperimentConfig
    from onestreamer.cache import load_or_create_shared_caption, _stream_key
    from onestreamer.memory import MemoryBank, MemoryEvent
    from onestreamer.video import read_recent_frames
    from onestreamer.prompts import MEMORY_DIRECT_QA_SYSTEM
    from onestreamer.ovobench import build_question_text
    p = recipes.protocol(dict(bench="streamingbench"))
    # the literals of onestreamer/local_runner.py; only the answer length is replaced
    assert (p["recent_frames"], p["recent_fps"], p["recent_resize_policy"], p["answer"]["memory_max_tokens"], p["answer"]["max_new_tokens"]) \
        == (16, 1.0, "source_pixels", 12000, 16)
    rows = index()
    mine = set(plan(rows, nshard)[shard])
    done = answers(model)
    todo = [g for g in rows if g["qid"] in mine and g["qid"] not in done]
    name = run_name(model)
    print(f"{name} shard {shard}/{nshard}: {len(mine)} questions, {len(mine & set(done))} answered, {len(todo)} to do", flush=True)
    if not todo:
        return
    sample = samples(rows, {g["video"] for g in todo})
    groups = {}
    for s in sample.values():                              # every question of a video sets a boundary of its timeline
        groups.setdefault(_stream_key(s), []).append(s)
    engine =OneStreamerEngine(model_path=MODELS[model], dtype="bfloat16", attn_implementation="flash_attention_2",
                               min_pixels=3136, max_pixels=100352)
    config = ExperimentConfig(path=Path(CACHE), models={model: MODELS[model]}, video_root=Path("/"), samples_path=Path(CACHE),
                              cache_root=Path(CACHE), caption=p["caption"], answer=p["answer"], variants=())
    timelines = {}
    path = f"{ROOT}/out/{name}.shard{shard}.jsonl"
    if os.path.exists(path) and not open(path, "rb").read().endswith(b"\n"):
        open(path, "a").write("\n")                        # finish a line cut off by a kill
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        for g in todo:
            s = sample[g["qid"]]
            caption, _, cache_path = load_or_create_shared_caption(
                engine=engine, config=config, model_alias=model, sample=s, video_path=Path(s.video), allow_create=True,
                stream_samples=groups[_stream_key(s)], timeline_memory=timelines)
            bank = MemoryBank(MemoryEvent.from_dict(e) for e in caption["events"])
            text, meta = bank.render_with_budget(mode="hierarchical", question=s.question,
                                                 tokenizer=engine.processor.tokenizer, max_tokens=p["answer"]["memory_max_tokens"])
            frames = read_recent_frames(s.video, s.start, s.end, recent_frames=p["recent_frames"], sample_fps=p["recent_fps"])
            start = time.monotonic()                       # the answer stage only
            pred = engine.answer(system=MEMORY_DIRECT_QA_SYSTEM, memory_text=text, recent_frames=frames,
                                 question_text=build_question_text(s), max_tokens=MAX_NEW_TOKENS,
                                 recent_resize_policy=p["recent_resize_policy"])
            f.write(json.dumps(dict(
                qid=g["qid"], pred=pred, gold=g["answer"], task=g["task"], video=g["video"], t=g["t"], end=s.end, model=model,
                memory_meta=meta, caption_counts=caption["counts"], caption_cache=str(cache_path),
                recent_timestamps=[t for t, _ in frames], runtime_seconds=time.monotonic() - start,
                **engine.last_input_metrics)) + "\n")
            f.flush()
            print(f"finished {name} {g['qid']}", flush=True)


def final_only(text):
    """The text of the last <answer> block, if any, else the whole text."""
    m = re.findall(r"<answer>\s*(.*?)\s*(?:</answer>|$)", text or "", re.S)
    if m and m[-1].strip():
        return m[-1].strip()
    m = re.split(r"(?im)^\s*(?:final\s+)?answer\s*:\s*", text or "")
    return m[-1].strip() if len(m) > 1 else (text or "").strip()


def visible(text):
    """The user-visible answer as the harness's Inference/inference.py takes it: the text after </Response>, if any."""
    return text.split("</Response>", 1)[-1].strip() if "</Response>" in text else text


def judge_in(model):
    """One row per question in index order, in the format scoring/judge_streambench.py reads; written once."""
    name = run_name(model)
    path = f"{ROOT}/out/os_judge/{name}.in.jsonl"
    if os.path.exists(path):
        print(f"{name}: input exists, left alone"); return
    rows, ans = index(), answers(model)
    rows = [g for g in rows if g["qid"] in ans]
    if len(ans) < N and not os.environ.get("OS_STB_ALLOW_PARTIAL"):
        print(f"{name}: {len(ans)}/{N} answers, not complete - skipped"); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for g in rows:
            f.write(json.dumps(dict(tag=name, qid=g["qid"], question=g["question"], label=g["answer"],
                                    predict=final_only(visible(ans[g["qid"]]["pred"])), **{"class": g["task"]})) + "\n")
    print(f"{name}: {len(rows)} rows written")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        import torch
        torch.cuda.init()
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "judge-in":
        judge_in(sys.argv[2])
    else:
        sys.exit(__doc__)
