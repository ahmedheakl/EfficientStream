#!/usr/bin/env python3
"""Evaluates EfficientStream-0.8B / -2B on a question file (OVO-Bench, StreamingBench, StreamBench, TwinPast).

Each video plays once through the streaming loop (kv_stream.CaptionStream) at FPS frames a second, and each question is
asked when the stream reaches its time. The answer prompt (kv_stream.answer) holds the captions written so far, the
earlier seconds that best match the question (MobileCLIP2-S0 frame retrieval; their KV read back from the store at
--store-bits bits), the last WINDOW seconds of video (the newest at source pixels) and the question. A question with a
`start` is asked on the stream of the video from `start` on, timed from it.

Writes one JSON line per question to <out prefix>.jsonl (the answer under runs.mega, read by scoring/score.py); a rerun
skips the questions already there. Run by scripts/eval_small.sh, which splits the videos into shards.

usage: stream_eval.py <questions.jsonl> <shard> <nshards> <out prefix> --model DIR --encoder DIR --store-bits {4,8}
Environment: ONESTREAMER_EVAL (answer prompt and option parsing), ES_DATA (videos named relative to it)."""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_stream  # noqa: E402
from streaming_qwen import CaptionMemory, FrameIndex, FrameMemory, Model, memory_text  # noqa: E402
from video_frames import seconds  # noqa: E402

if "ONESTREAMER_EVAL" not in os.environ:
    sys.exit("set ONESTREAMER_EVAL to the Eval directory of the OneStreamer release (configs/paths.sh)")
sys.path.insert(0, os.path.join(os.environ["ONESTREAMER_EVAL"], "Proactive_Eval/OneStreamer/src"))
from onestreamer.ovobench import POST_PROMPT, parse_option  # noqa: E402
from onestreamer.prompts import MEMORY_DIRECT_QA_SYSTEM  # noqa: E402

FPS = 4                  # frames read per second of video
WINDOW = 8               # seconds kept in the attention layers and shown with a question
MAX_PIXELS = 230400      # pixel cap of the stream's frames (640x360)
SOURCE_PIXELS = 10 ** 9  # the newest second: no cap
K = 32                   # earlier seconds retrieved at most


def question_text(q):
    if not q.get("options"):                              # open-ended (StreamBench): the question as is
        return q["question"]
    lines = [f"Question:\n{q['question']}", "Options:"] + [f"{k}. {v}" for k, v in q["options"].items()]
    return "\n".join(lines + [POST_PROMPT, "Best option:("])


def max_tokens(q):
    """Answer length: the question's own `maxtok` (16 on OVO-Bench forward), else 96 for multiple choice, 128 open."""
    return q.get("maxtok") or (96 if q.get("options") else 128)


def answered(path):
    """The qids already in the output file. A job killed mid-write can leave a line of zero bytes or one without its end:
    such a line is skipped (the question is asked again), and the next record starts on a line of its own."""
    done = set()
    if not os.path.exists(path):
        return done
    for line in open(path, errors="replace"):
        try:
            done.add(json.loads(line.replace("\x00", ""))["qid"])
        except (json.JSONDecodeError, KeyError):
            pass
    with open(path, "rb") as f:
        n = f.seek(0, 2)
        torn = n > 0 and f.seek(n - 1) >= 0 and f.read(1) != b"\n"
    if torn:
        with open(path, "a") as f:
            f.write("\n")
    return done


def ask(m, stream, captions, frames, recent, q, bits):
    """Question q now, with the window's seconds `recent` (the newest at source pixels) and the stored seconds before
    the window that match it. The record written for the question."""
    rec = dict(qid=q["qid"], bench=q["bench"], task=q.get("task"), time=q["time"], answer=q["answer"],
               stored_seconds=len(stream.store.seconds))
    t0 = time.time()
    found = frames.retrieve(q["question"], before=recent[0].second, k=K)
    sec = sorted({int(t) for t in found if int(t) in stream.store.seconds}); search = time.time() - t0
    r = kv_stream.answer(m, recent, stream.store, sec, memory_text(captions.events), question_text(q),
                         MEMORY_DIRECT_QA_SYSTEM, max_tokens(q), bits)
    letter = parse_option(r["answer"], "".join(q["options"])) if q.get("options") else None
    run = dict(answer=r["answer"] if letter is None else r["answer"][:80], letter=letter,
               right=letter == q["answer"] if q.get("options") else None, ttft=round(r["ttft"], 4),
               total=round(r["total"], 4), prompt_tokens=r["prompt_tokens"], spliced=r["spliced"], seconds=sec,
               search=round(search, 4))
    rec["runs"] = {"mega": run}                           # the key scoring/score.py reads
    rec.update(rolled=stream.rolled, captions=stream.captions, store_mb=round(stream.store.mb(), 2),
               context_tokens=stream.cache.get_seq_length())
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("questions"); ap.add_argument("shard", type=int); ap.add_argument("nshards", type=int)
    ap.add_argument("out", help="output prefix: writes <out>.jsonl")
    ap.add_argument("--model", required=True, help="the model directory (EfficientStream-0.8B / -2B)")
    ap.add_argument("--encoder", default=os.environ.get("ES_ENCODER"), help="the MobileCLIP2-S0 directory (env ES_ENCODER)")
    ap.add_argument("--store-bits", type=int, choices=(4, 8), required=True,
                    help="the retrieved seconds' KV read back at 4 or 8 bits")
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    for q in qs:                                          # question files name their videos relative to ES_DATA
        if not os.path.isabs(q["video"]):
            q["video"] = os.path.join(os.environ["ES_DATA"], q["video"])
    streams = sorted({(q["video"], q.get("start", 0.0)) for q in qs})[a.shard::a.nshards]
    done = answered(a.out + ".jsonl")
    kv_stream.register()
    # the language model on SDPA, the vision tower on flash attention (its SDPA outputs are wrong on AMD GPUs)
    m = Model(a.model, attn=dict(text_config=kv_stream.ATTENTION, vision_config="flash_attention_2"))
    index = FrameIndex(a.encoder)
    out = open(a.out + ".jsonl", "a")

    def save(rec, n_sec, t_stream):                       # with the stream's seconds so far and their time
        rec.update(stream_seconds=n_sec, stream_s=round(t_stream, 2))
        out.write(json.dumps(rec) + "\n"); out.flush()

    for video, start in streams:
        todo = sorted([q for q in qs if (q["video"], q.get("start", 0.0)) == (video, start) and q["qid"] not in done],
                      key=lambda q: q["time"])
        if not todo:
            continue
        stream, captions, frames = kv_stream.CaptionStream(m, WINDOW), CaptionMemory(), FrameMemory(index)
        recent, newest = [], None                         # the window's seconds (capped); the newest at source pixels
        t_stream, n_sec = 0.0, 0
        for s, fr, tm in seconds(video, FPS, start):
            while todo and todo[0]["time"] <= s:          # asked before the first second at or after its time goes in
                save(ask(m, stream, captions, frames, recent[:-1] + [newest], todo.pop(0), a.store_bits), n_sec, t_stream)
            if not todo:
                break
            t0 = time.time()
            frames.add(s, fr[0])
            low = m.second(fr, tm, s, MAX_PIXELS)
            newest = m.second(fr, tm, s, SOURCE_PIXELS)
            answer = stream.update(low, newest)
            recent.append(low); del recent[:-WINDOW]
            captions.add(answer, float(s), float(s + 1))
            t_stream += time.time() - t0; n_sec += 1
        for q in todo:                                    # questions at or after the video's last second
            save(ask(m, stream, captions, frames, recent[:-1] + [newest], q, a.store_bits), n_sec, t_stream)
    print("STREAM_EVAL_DONE", a.shard, flush=True)


if __name__ == "__main__":
    main()
