"""Rollouts: a model streams each training record and every answer it gives is recorded (the input of correct.py).

The session is the KV-cached OVO-Timing session of the release (efficientstream/proactive/ovot_session.py, on OneStreamer's
harness): the OVO-Timing system prompt and the record's request at the start of the stream, decisions from the request's
second on, a 64-frame window, the record's prepared frames 4 per second. The whole record is streamed, its appended seconds
included. Decoding: the release sampler (temperature 0.7, top-p 0.8, top-k 20, at most 128 tokens) seeded 42 + the record's
line number, or --greedy (temperature 0). ViSpeak records: the task's instruction is the request (data.VISPEAK_TASKS), decisions
from second 0, and every text prompt is a user turn at its second, before that second's frames.

Writes <out>/rollout_<shard>.jsonl, one line per record: ref, answers [[t, text], ...] (t = the end of the answer's second),
rounds; records already written are skipped, so an interrupted shard can be rerun.
usage: python training/rollout.py --model <dir> --records <jsonl> --out <dir> [--greedy] [--shard k --nshards n]
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--records", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--greedy", action="store_true")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "efficientstream" / "proactive")]
import data as D  # noqa: E402  (puts the harness's VLMEvalKit on the path)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import set_seed  # noqa: E402
from vlmeval.vlm.qwen3_ovotiming.utils import _Qwen3VLInferenceFastEngine  # noqa: E402
from vlmeval.vlm.qwen3_vl.model import Qwen3VLChat  # noqa: E402
from ovot_session import KVStreamingSession  # noqa: E402


class Session(KVStreamingSession):
    """The second's text prompts (extra) as user turns before its frames, as data._messages_vispeak renders them."""
    extra = ()

    def _round_text(self, time_secs, grids):
        return "".join(f"<|im_start|>user\n{t}<|im_end|>\n" for t in self.extra) + super()._round_text(time_secs, grids)


model = Qwen3VLChat(model_path=args.model, seed=42, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, do_sample=True,
                    max_new_tokens=128)
engine = _Qwen3VLInferenceFastEngine(model)
system = D.system_prompt()
records = [json.loads(line) for line in open(args.records)]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
path = out / f"rollout_{args.shard:02d}.jsonl"
done = {json.loads(line)["ref"] for line in open(path)} if path.exists() else set()
todo = [(i, r) for i, r in enumerate(records) if i % args.nshards == args.shard and r["ref"] not in done]
with open(path, "a") as fo:
    for i, r in todo:
        task = r.get("vispeak")
        prompts = {}
        for p in r.get("prompts") or [] if task else []:
            if p.get("kind", "text") == "text" and p.get("at") is not None:
                prompts.setdefault(int(float(p["at"])), []).append(p["text"])
        qt, n, answers = D.request_second(r), D.n_rounds(r), []
        if n > qt:
            set_seed(42 + i)
            frames = np.load(r["frames"], mmap_mode="r")
            s = Session(engine, system=system, question=D.VISPEAK_TASKS[task] if task else r["prompts"][0]["text"], question_time=qt,
                        global_question=True, max_num_frames=64, max_tokens=128, temperature=0.0 if args.greedy else 0.7)
            for k in range(n):
                images = [Image.fromarray(np.asarray(f)) for f in frames[4 * k:4 * k + 4]]
                if not images:
                    break
                s.extra = prompts.get(k, [])
                answer = s.step_frames(images, [(k + j / D.FPS, k + (j + 1) / D.FPS) for j in range(len(images))], k)
                if k >= qt and answer and D.RESP in answer:
                    answers.append([float(k + 1), answer.split(D.RESP, 1)[1].strip()])
            s.reset()
        fo.write(json.dumps(dict(ref=r["ref"], answers=answers, rounds=n), ensure_ascii=False) + "\n")
        fo.flush()
print(f"rollout: shard {args.shard}, {len(todo)} records -> {path}", file=sys.stderr)
