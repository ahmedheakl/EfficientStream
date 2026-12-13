"""Stage 0, streaming training: a Qwen base model learns the per-second streaming protocol on OneStreamer-1M and
LLaVA-Video-178K (the records of stream_data.py). All of the language model and the vision projector are trained; the
vision blocks are frozen. Five state tokens are added: </Response> </Standby> </Silence> </Summary> </Observe>.

A streaming record becomes one-second rounds, laid out as OneStreamer's caption stream builds them at inference
(onestreamer/caption_video.py, VideoCaptionSession.encode): the second's 4 frames as two temporal blocks, each labeled
"<t seconds>", the round closed by "<a-b seconds>"; one user turn per round, one assistant turn per round: </Silence>,
</Standby>, or </Observe>, </Summary>, </Response> followed by the text. A prompt goes into the user turn of the second it
was asked. Caption-memory records use the release's caption system prompt and instruction, the other streaming records their
own system prompt or the OVO-Timing streaming one. Rounds are cut into windows of at most 32 (the inference context: 32
rounds = 128 frames); a later window repeats the prompts already asked in its first turn. Each record trains one window: a
window with a content output when it has one, drawn by the record's ref. Records without times (ordinary QA) become one
turn over 32 frames spread over the clip (an image: one two-frame block); a LLaVA-Video conversation keeps all its turns.
Learned: every content output; of the state rounds, every round whose state differs from the round before and a seeded
15% of the others. Sequences are cut at 24,000 tokens.

Recipe: one pass over the windows (shuffled with seed 0), 192 windows per optimizer step over all GPUs (one window per GPU
per micro-step, gradients accumulated); AdamW (0.9, 0.999), no weight decay, peak learning rate 1e-5, linear warm-up over 3%
of the steps, then a cosine to 0; gradient clipping 1.0. The loss is the mean next-token cross-entropy over a window's
learned tokens, averaged over the step's windows; the language-model head runs only where the next token is learned.
float32 master weights, bfloat16 compute, FSDP sharded within a node and replicated across nodes, FlashAttention-2,
activation checkpointing. out/last holds a resume point every 25 steps; out/final is the bfloat16 checkpoint.

The prompts, the frame layout and the caption protocol come from OneStreamer's evaluation code (ONESTREAMER_EVAL).
usage: torchrun --nproc_per_node <gpus> [--nnodes ...] training/stream_train.py --model <base> --records <jsonl> --out <dir>
       python training/stream_train.py check --model <base> --records <jsonl> [--n 8]     (CPU: a few windows)
"""
import argparse
import contextlib
import functools
import inspect
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

EV = os.environ.get("ONESTREAMER_EVAL", "")
for p in ("Proactive_Eval/OneStreamer/src", "Proactive_Eval", "VLMEvalKit"):
    if EV and os.path.join(EV, p) not in sys.path:
        sys.path.insert(0, os.path.join(EV, p))
import onestreamer.caption_video as cv  # noqa: E402
from onestreamer.prompts import V50_TRAINING_CAPTION_SYSTEM, get_caption_control_protocol  # noqa: E402

STATE_TOKENS = ["</Response>", "</Standby>", "</Silence>", "</Summary>", "</Observe>"]
TAG = {"silence": "</Silence>", "standby": "</Standby>", "observe": "</Observe>", "summary": "</Summary>", "response": "</Response>"}
WINDOW = 32             # rounds per window
P_KEEP = 0.15           # share of the unchanged state rounds that are learned
MAX_TOKENS = 24000
BATCH = 192             # windows per optimizer step, over all GPUs
LR = 1e-5
SEED = 0
CKPT_EVERY = 25
PIXELS = dict(min_pixels=3136, max_pixels=100352)


def streaming_system():
    from vlmeval.dataset.ovo_timing import _streaming_system_prompt
    return _streaming_system_prompt()


class Encoder:
    """The release's per-second visual encoding without a model (VideoCaptionSession.encode only needs the processor)."""

    def __init__(self, processor):
        self.engine = type("E", (), {"processor": processor})()
        self.min_pixels, self.max_pixels = PIXELS["min_pixels"], PIXELS["max_pixels"]

    encode = cv.VideoCaptionSession.encode


def media_duration(r):
    """Seconds of a record's media: a video (after its offset), a frame folder at media_fps, an image."""
    import cv2
    kind = r.get("media_kind")
    if kind == "image":
        return 1.0
    if kind == "frames":
        return len([f for f in os.listdir(r["media"]) if f.lower().endswith((".jpg", ".jpeg", ".png"))]) / r["media_fps"]
    cap = cv2.VideoCapture(r["media"])
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    return dur - r.get("media_offset", 0.0)


def read_frames(path, times, r=None):
    """RGB frames at the given seconds (the nearest frame): of an image (the same at every time), a JPEG frame folder at
    media_fps, or a video whose second 0 is at media_offset."""
    import cv2
    from PIL import Image
    r = r or {}
    if r.get("media_kind") == "image":
        im = Image.open(path).convert("RGB")
        return [im] * len(times)
    if r.get("media_kind") == "frames":
        fs = sorted(f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        idx = [min(max(0, int(round(t * r["media_fps"]))), len(fs) - 1) for t in times]
        got = {i: Image.open(os.path.join(path, fs[i])).convert("RGB") for i in set(idx)}
        return [got[i] for i in idx]
    times = [t + r.get("media_offset", 0.0) for t in times]
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    want = [min(max(0, int(round(t * fps))), max(0, n - 1)) for t in times]
    out, frame = {}, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    cur = want[0] - 1
    for w in sorted(set(want)):
        if w - cur > 120:
            cap.set(cv2.CAP_PROP_POS_FRAMES, w)
            cur = w - 1
        while cur < w:
            ok, f = cap.read()
            if not ok:
                break
            frame, cur = f, cur + 1
        if frame is None:
            raise RuntimeError(f"no frame at {w} in {path}")
        out[w] = Image.fromarray(frame[:, :, ::-1])
    cap.release()
    return [out[w] for w in want]


def rounds_of(r):
    """(start second, [(round k, state or None, [content outputs], [prompt texts])]) of a streaming record, or None when
    the record has no times. Round k covers [start + k - 1, start + k]."""
    tl = r.get("timeline") or []
    if not tl or all(e.get("at") is None and not e.get("interval") for e in tl):
        return None
    end = max([e["interval"][1] for e in tl if e.get("interval")] + [e["at"] for e in tl if e.get("at") is not None])
    start = (r.get("video_ranges") or [[0.0, end]])[0][0]
    n = int(math.ceil(end - start - 1e-6))
    R = {k: [None, [], []] for k in range(1, n + 1)}
    for e in tl:
        if e.get("interval"):
            a, b = e["interval"]
            for k in range(int(round(a - start)) + 1, int(round(b - start)) + 1):
                if k in R:
                    R[k][0] = e["type"]
        elif e.get("at") is not None:
            k = max(1, int(round(e["at"] - start)))
            if k in R:
                R[k][1].append(TAG.get(e["type"], "</Response>") + e["text"])
    for p in r.get("prompts") or []:
        if p.get("at") is not None:
            k = max(1, int(round(p["at"] - start)))
            if k in R:
                R[k][2].append(p["text"])
    return start, [(k, *R[k]) for k in sorted(R)]


def windows(path, rank, world):
    """(record, window) items, one per record, shuffled; all items and this rank's share."""
    items = []
    for line in open(path):
        r = json.loads(line)
        rr = None if "conversations" in r else rounds_of(r)
        nw = 1 if rr is None else max(1, math.ceil(len(rr[1]) / WINDOW))
        if nw == 1:
            items.append((r, 0))
            continue
        content = [w for w in range(nw) if any(o for _, _, o, _ in rr[1][w * WINDOW:(w + 1) * WINDOW])]
        items.append((r, random.Random(r["ref"]).choice(content or list(range(nw)))))
    random.Random(SEED).shuffle(items)
    n = len(items) // world * world
    return items[:n], items[rank:n:world]


class Samples(torch.utils.data.Dataset):
    """(record, window) -> input_ids, labels, pixel_values_videos, video_grid_thw."""

    def __init__(self, items, processor):
        self.items, self.proc, self.enc, self.tok = items, processor, Encoder(processor), processor.tokenizer
        self.cap, self.sys_stream = get_caption_control_protocol(None), streaming_system()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        for k in range(20):                     # an unreadable video costs its sample, not the run
            j = (i + k) % len(self.items)
            try:
                return self.isolated(j)
            except Exception as e:
                print(f"skipped {self.items[j][0]['ref']}: {str(e)[:120]}", flush=True)
        raise RuntimeError("20 unreadable records in a row")

    def isolated(self, i, timeout=300):
        """self.item(i) in a forked child: a video that crashes or hangs the decoder does not take the worker down."""
        path = f"/dev/shm/stream_train_{os.getpid()}_{i}.pt"
        pid = os.fork()
        if pid == 0:
            code = 3
            try:
                torch.save(self.item(i), path)
                code = 0
            except BaseException as e:
                print(f"item {i}: {str(e)[:120]}", flush=True)
            os._exit(code)
        t0 = time.time()
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.time() - t0 > timeout:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                status = None
                break
            time.sleep(0.02)
        try:
            if status is not None and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
                return torch.load(path)
            raise RuntimeError("decoding timed out" if status is None else f"decoding failed (status {status})")
        finally:
            if os.path.exists(path):
                os.remove(path)

    def chat(self, msgs, sup):
        """Token ids and labels; the assistant turns marked in sup are learned (their text and <|im_end|>)."""
        ids, lab = [], []
        nl = self.tok("\n", add_special_tokens=False)["input_ids"]
        for (role, text), s in zip(msgs, sup):
            t = self.tok(f"<|im_start|>{role}\n", add_special_tokens=False)["input_ids"]
            b = self.tok(text + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids += t + b + nl
            lab += [-100] * len(t) + (b if s else [-100] * len(b)) + [-100] * len(nl)
        return ids, lab

    def item(self, i):
        r, w = self.items[i]
        rng = random.Random(f"{r['ref']}#{w}")
        is_cap = r["task_key"].startswith("Proactive_Caption_Memory")
        msgs, sup, tensors = [], [], []
        if "conversations" in r:                                    # LLaVA-Video QA: every turn of the conversation
            dur = media_duration(r)
            ts = [dur * (j + 0.5) / 32 for j in range(32)]
            u = self.enc.encode(cv.VideoUpdate(0.0, dur, read_frames(r["media"], ts), ts))
            tensors.append(u["tensors"])
            msgs, sup = [("system", "You are a helpful assistant.")], [False]
            for j, c in enumerate(r["conversations"]):
                text = c["value"].replace("<image>\n", "").replace("<image>", "").strip()
                if c["from"] == "human":
                    msgs.append(("user", (u["visual"] + "\n" if j == 0 else "") + text))
                    sup.append(False)
                else:
                    msgs.append(("assistant", text))
                    sup.append(True)
        elif rounds_of(r) is None:                                  # ordinary QA: one turn over the clip
            dur = media_duration(r)
            a, b = (r.get("video_ranges") or [[0.0, dur]])[0]
            n = 2 if r.get("media_kind") == "image" else 32
            ts = [a + (b - a) * (j + 0.5) / n for j in range(n)]
            u = self.enc.encode(cv.VideoUpdate(a, b, read_frames(r["media"], ts, r), ts))
            tensors.append(u["tensors"])
            q = "\n".join(p["text"] for p in r.get("prompts") or [])
            ans = " ".join(e["text"] for e in r["timeline"] if e.get("text"))
            msgs = [("system", r.get("system") or "You are a helpful assistant."), ("user", u["visual"] + "\n" + q),
                    ("assistant", ans.strip())]
            sup = [False, False, True]
        else:                                                       # streaming: the window's one-second rounds
            start, rounds = rounds_of(r)
            rounds = rounds[w * WINDOW:(w + 1) * WINDOW]
            asked = [p["text"] for p in r.get("prompts") or [] if p.get("at") is not None and p["at"] - start <= rounds[0][0] - 1]
            msgs.append(("system", V50_TRAINING_CAPTION_SYSTEM if is_cap else (r.get("system") or self.sys_stream)))
            sup.append(False)
            allts = [start + k - 1 + q / 4 for k, *_ in rounds for q in range(4)]
            allfr = read_frames(r["media"], allts, r)
            prev = None
            for j, (k, state, outs, prompts) in enumerate(rounds):
                t0 = start + k - 1
                u = self.enc.encode(cv.VideoUpdate(t0, t0 + 1, allfr[4 * j:4 * j + 4], allts[4 * j:4 * j + 4]))
                tensors.append(u["tensors"])
                if is_cap:
                    text = self.cap.instruction.replace("<VIDEO_CONTEXT>", u["visual"]) if j == 0 else u["visual"]
                else:
                    text = "\n".join((asked if j == 0 else []) + prompts + [u["visual"]])
                msgs.append(("user", text))
                sup.append(False)
                if outs:
                    msgs.append(("assistant", "\n".join(outs)))
                    sup.append(True)
                    prev = "content"
                else:
                    st = TAG.get(state or "silence")
                    msgs.append(("assistant", st))
                    sup.append(st != prev or rng.random() < P_KEEP)
                    prev = st
        ids, lab = self.chat(msgs, sup)
        pv = torch.cat([t["pixel_values_videos"] for t in tensors])
        grid = torch.cat([t["video_grid_thw"] for t in tensors])
        return dict(input_ids=torch.tensor(ids[:MAX_TOKENS]), labels=torch.tensor(lab[:MAX_TOKENS]),
                    pixel_values_videos=pv, video_grid_thw=grid)


def window_loss(model, b, extra):
    """Mean cross-entropy over the learned tokens; the head runs only at the positions whose next token is learned."""
    kw = dict(input_ids=b["input_ids"][None], pixel_values_videos=b["pixel_values_videos"].to(torch.bfloat16),
              video_grid_thw=b["video_grid_thw"], **extra)
    keep = (b["labels"][1:] != -100).nonzero()[:, 0]
    if len(keep) == 0:                                              # nothing learned: a zero loss that keeps the graph
        return model(logits_to_keep=1, **kw).logits.sum() * 0
    logits = model(logits_to_keep=keep, **kw).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), b["labels"][keep + 1])


def load_processor(path):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(path)
    proc.tokenizer.add_tokens(STATE_TOKENS, special_tokens=True)
    ids = proc.tokenizer.convert_tokens_to_ids(STATE_TOKENS)
    assert len(set(ids)) == len(STATE_TOKENS), ids
    return proc, ids


def train(a):
    from torch.distributed.checkpoint import load as dcp_load, save as dcp_save
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
    from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
    from transformers import AutoModelForImageTextToText
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    per = int(os.environ["LOCAL_WORLD_SIZE"])
    assert BATCH % world == 0, f"{world} GPUs do not divide the batch of {BATCH}"
    dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    mesh = init_device_mesh("cuda", (world // per, per), mesh_dim_names=("replicate", "shard"))
    proc, ids = load_processor(a.model)
    _, mine = windows(a.records, rank, world)
    accum = BATCH // world
    steps = len(mine) // accum
    if rank == 0:
        print(f"windows per rank {len(mine)}, accumulation {accum}, optimizer steps {steps}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32, attn_implementation="flash_attention_2")
    if max(ids) >= model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(proc.tokenizer))
    # Qwen3.5 takes the modality of every token for its positions: text 0, image 1, video 2
    mm_types = "mm_token_type_ids" in inspect.signature(model.forward).parameters
    vpad = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    model.model.visual.requires_grad_(False)
    model.model.visual.merger.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = {type(m) for m in model.model.language_model.layers} | {type(m) for m in model.model.visual.blocks}
    model = FSDP(model, device_mesh=mesh, sharding_strategy=ShardingStrategy.HYBRID_SHARD, use_orig_params=True, device_id=dev,
                 auto_wrap_policy=functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda m: type(m) in layers),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    os.makedirs(a.out, exist_ok=True)
    last, step = os.path.join(a.out, "last"), 0
    if os.path.exists(os.path.join(last, "meta.json")):
        msd, osd = get_state_dict(model, opt)
        state = {"model": msd, "optim": osd}
        dcp_load(state, checkpoint_id=last)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        step = json.load(open(os.path.join(last, "meta.json")))["step"]
        for _ in range(step):
            sched.step()
        if rank == 0:
            print("resumed at step", step, flush=True)

    dl = torch.utils.data.DataLoader(Samples(mine[step * accum:], proc), batch_size=None, shuffle=False, num_workers=3,
                                     prefetch_factor=4, persistent_workers=True)
    model.train()
    t0, start, stats = time.time(), step, np.zeros(4)
    for j, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}
        sync = (j + 1) % accum == 0                         # gradients are reduced once per optimizer step
        with contextlib.nullcontext() if sync else model.no_sync():
            extra = {"mm_token_type_ids": ((b["input_ids"] == vpad).int() * 2)[None]} if mm_types else {}
            loss = window_loss(model, b, extra)
            (loss / accum).backward()
        stats += [loss.item(), 1, len(b["input_ids"]), int((b["labels"] != -100).sum())]
        if not sync:
            continue
        model.clip_grad_norm_(1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            s = torch.tensor(stats, device=dev)
            dist.all_reduce(s)
            if rank == 0:
                print(f"step {step}/{steps} loss {s[0] / s[1]:.4f} lr {sched.get_last_lr()[0]:.2e} tokens/window {s[2] / s[1]:.0f} "
                      f"learned/window {s[3] / s[1]:.0f} {(time.time() - t0) / (step - start):.1f} s/step", flush=True)
            stats[:] = 0
        if step % CKPT_EVERY == 0 or step == steps:
            msd, osd = get_state_dict(model, opt)
            dcp_save({"model": msd, "optim": osd}, checkpoint_id=last)
            if rank == 0:
                json.dump({"step": step}, open(os.path.join(last, "meta.json"), "w"))
            del msd, osd
            torch.cuda.empty_cache()
        if step >= steps:
            break
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        sd = model.state_dict()
    if rank == 0:
        final = os.path.join(a.out, "final")
        model.module.save_pretrained(final, state_dict={k: v.to(torch.bfloat16) for k, v in sd.items()})
        proc.save_pretrained(final)
        print("saved", final, flush=True)
    dist.barrier()
    dist.destroy_process_group()


def check(a):
    """A few windows rendered on the CPU: token counts, the text without the vision tokens, the learned text."""
    proc, ids = load_processor(a.model)
    print("state token ids", ids)
    vpad = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    items, _ = windows(a.records, 0, 1)
    ds = Samples(items[:a.n], proc)
    for i in range(min(a.n, len(items))):
        s, r = ds.item(i), items[i][0]
        m = s["labels"] != -100
        assert int((s["input_ids"] == vpad).sum()) == int((s["video_grid_thw"].prod(1) // 4).sum()) or len(s["input_ids"]) == MAX_TOKENS
        print(f"== {r['task_key']} window {items[i][1]}: tokens {len(s['input_ids'])}, learned {int(m.sum())}")
        print("   text:", proc.tokenizer.decode([t for t in s["input_ids"].tolist() if t != vpad])[:600].replace("\n", " | "))
        print("   learned:", proc.tokenizer.decode(s["labels"][m].tolist())[:300].replace("\n", " | "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="train", choices=["train", "check"])
    ap.add_argument("--model", required=True, help="the Qwen base model (a local copy or a Hugging Face id)")
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", help="train: the output folder")
    ap.add_argument("--n", type=int, default=8, help="check: windows to render")
    a = ap.parse_args()
    if a.cmd == "train":
        assert a.out, "--out is required"
        train(a)
    else:
        check(a)
