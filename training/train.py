"""LoRA training of a streaming model on training records, one whole record per sequence (data.py renders it).

--stage stage1  Learned: every answer turn and the state turns PSTL keeps (data.stage1_states), on the record with its
                appended </Silence> seconds.
--stage round   On-policy correction (records from correct.py). Learned: every labeled answer turn, and on each of the start
                model's own wrong answers its decision token, trained to the second's labeled quiet state. Every other quiet
                second is not learned but anchored: a forward KL over the vocabulary at its decision token, from the start
                model (these weights with the adapters off, on the same sequence) to the model, times --anchor_weight. On
                ViSpeak records the quiet seconds within 2 seconds of a labeled answer are neither learned nor anchored.
                --onset_weight multiplies the decision-token loss of the answers listed in a record's onset_rounds.

Shared recipe: LoRA rank 64, alpha 128, dropout 0 on the language model's attention and MLP projections (for Qwen3.5 also the
Gated DeltaNet projections); vision tower, projector, embeddings and head frozen. One pass over the records (shuffled with
--seed), 32 records per optimizer step over all GPUs; AdamW (0.9, 0.95), eps 1e-8, no weight decay, gradient clipping 1.0;
peak LR 1e-4, linear warm-up over max(1, int(0.03 * steps)) steps, then a cosine down to 1e-5. Per step the loss is the sum of
the cross-entropy over all learned tokens plus, per record, anchor_weight x its mean KL x its learned tokens, divided by the
step's learned tokens. bfloat16 weights, float32 adapters under bfloat16 autocast, FlashAttention-2, activation checkpointing,
DDP with one process per GPU. --total_steps T --stop_step S: the warm-up and cosine of a T-step run, stopped after S steps;
the records are drawn in seeded passes, as many as S steps take. Saves out/adapter and the merged bfloat16 checkpoint
out/merged (merge.py); out/last holds a resume point every 10 steps.

usage: torchrun --nproc_per_node <gpus> training/train.py --stage stage1|round --model <dir> --records <jsonl> --out <dir>
       [--anchor_weight 1] [--onset_weight 1] [--total_steps T --stop_step S] [--seed 42]
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from merge import save_merged  # noqa: E402

BATCH = 32              # records per optimizer step, over all GPUs
LR = 1e-4                # peak; the cosine ends at 0.1 x LR
LORA_R, LORA_ALPHA = 64, 128
VISPEAK_BAND = 2        # round stage, ViSpeak records: quiet seconds this close to a labeled answer are left free
MLP_CHUNK = 16384       # Qwen3-VL: a longer sequence's MLP runs in pieces of this many tokens (activation memory)
CKPT_EVERY = 10
TARGET = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
          r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "round"], required=True)
    ap.add_argument("--model", required=True, help="the start model (round: also the anchor's reference)")
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor_weight", type=float, default=1.0)
    ap.add_argument("--onset_weight", type=float, default=1.0)
    ap.add_argument("--total_steps", type=int, default=0)
    ap.add_argument("--stop_step", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    assert a.stage == "round" or (a.anchor_weight == 1.0 and a.onset_weight == 1.0), "anchor and onset weights are round options"
    assert bool(a.total_steps) == bool(a.stop_step) and a.stop_step <= a.total_steps, "--total_steps and --stop_step go together"
    return a


def plan(recs, world):
    """Per step, per rank, the records it runs: a step's records sorted by length, each to the least loaded rank with room."""
    steps = []
    for s in range(0, len(recs), BATCH):
        part = sorted(recs[s:s + BATCH], key=lambda r: -r["prefix_tokens"])
        m = math.ceil(len(part) / world)
        bins, load = [[] for _ in range(world)], [0] * world
        for r in part:
            k = min((k for k in range(world) if len(bins[k]) < m), key=lambda k: load[k])
            bins[k].append(r)
            load[k] += r["prefix_tokens"]
        steps.append(bins)
    return steps


def identity(b):
    return b


class Samples(torch.utils.data.Dataset):
    """(record, dummy) -> one training sequence. A dummy pass (a rank with fewer records in a step) learns nothing."""

    def __init__(self, items, model_path, stage, onset, hybrid):
        self.items, self.model_path, self.stage, self.onset, self.hybrid, self.proc = items, model_path, stage, onset, hybrid, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rec, dummy = self.items[i]
        if self.proc is None:
            from transformers import AutoProcessor
            torch.set_num_threads(4)
            self.proc, self.system = AutoProcessor.from_pretrained(self.model_path), D.system_prompt()
        tok, n = self.proc.tokenizer, D.n_rounds(rec)
        frames = np.load(rec["frames"], mmap_mode="r")[:4 * n]
        msgs, tags = D.messages(rec, n, self.system, own=self.stage == "round")
        x = D.encode(self.proc, msgs, np.asarray(frames))
        states = D.stage1_states(rec["ref"], tags, D.n_record_turns(rec, self.system)) if self.stage == "stage1" else set()
        lab, turns = D.labels(tok, x["input_ids"][0].tolist(), tags, states)
        lab = torch.tensor(lab)
        anchored, onset = [], []
        if self.stage == "round" and not dummy:
            near = set()
            if rec.get("vispeak"):
                near = {j + d for j, t in enumerate(turns) if t[2] == D.RESP for d in range(-VISPEAK_BAND, VISPEAK_BAND + 1)}
            anchored = [s for j, (s, e, tag) in enumerate(turns) if tag in (D.SIL, D.STBY) and j not in near]
            if self.onset:
                qt, resp_id = D.request_second(rec), tok.convert_tokens_to_ids(D.RESP)
                for k in rec.get("onset_rounds") or []:
                    j = int(k) - qt
                    assert 0 <= j < len(turns) and turns[j][2] == D.RESP and int(lab[turns[j][0]]) == resp_id, (rec["ref"], k)
                    onset.append(turns[j][0])
        if dummy:
            lab[:] = -100
        out = dict(input_ids=x["input_ids"][0], attention_mask=x["attention_mask"][0], pixel_values=x["pixel_values"],
                   image_grid_thw=x["image_grid_thw"], labels=lab, dummy=dummy,
                   anchored=torch.tensor(anchored, dtype=torch.long), onset=torch.tensor(sorted(onset), dtype=torch.long))
        if self.hybrid and "mm_token_type_ids" in x:        # Qwen3.5: the image positions for the multimodal rotary index
            out["mm_token_type_ids"] = x["mm_token_type_ids"][0]
        return out


def main():
    A = parse_args()
    rank, world, local = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    recs = [json.loads(line) for line in open(A.records)]
    n_distinct = len(recs)
    recs.sort(key=lambda r: r["ref"])
    random.Random(A.seed).shuffle(recs)
    if A.total_steps:                                       # seeded passes over the records, as many as stop_step steps take
        need, order, c = A.stop_step * BATCH, [], 0
        while len(order) < need:
            x = list(recs)
            random.Random(A.seed + c).shuffle(x)
            order += x
            c += 1
        recs = order[:need]
    steps = plan(recs, world)
    n_steps = len(steps)
    mine, bound = [], [0]                                   # this rank's passes; bound[s]: the first pass of step s
    for bins in steps:
        m = max(len(b) for b in bins)
        mine += [(r, False) for r in bins[rank]] + [(bins[rank][-1] if bins[rank] else bins[0][-1], True)] * (m - len(bins[rank]))
        bound.append(len(mine))

    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.tuners.tuners_utils import BaseTunerLayer
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForImageTextToText
    torch.manual_seed(A.seed)
    random.seed(A.seed)
    np.random.seed(A.seed)
    model = AutoModelForImageTextToText.from_pretrained(A.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(dev)
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGET))
    for m in model.modules():                               # adapters stay float32 (peft's default)
        if isinstance(m, BaseTunerLayer):
            m.cast_input_dtype_enabled = False              # bfloat16 activations go in under autocast, no float32 copy
        if type(m).__name__ == "Qwen3VLTextMLP":
            f = m.forward
            m.forward = (lambda f: lambda x: f(x) if x.shape[1] <= MLP_CHUNK else
                         torch.cat([checkpoint(f, c, use_reentrant=False) for c in x.split(MLP_CHUNK, 1)], 1))(f)
    params = [p for p in model.parameters() if p.requires_grad]
    hybrid = getattr(model.config, "model_type", "") == "qwen3_5"   # Qwen3.5 (Gated DeltaNet + attention layers)
    if rank == 0:
        n_mod = sum(1 for name, _ in model.named_modules() if name.endswith(".lora_A"))
        print(f"train: {A.stage}, {len(recs)} records ({n_distinct} distinct), {n_steps} steps, {world} GPUs, {n_mod} LoRA modules, "
              f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable", flush=True)

    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    T = A.total_steps or n_steps
    warm = max(1, int(0.03 * T))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    os.makedirs(A.out, exist_ok=True)
    ck, step = A.out + "/last", 0
    if os.path.exists(ck + "/meta.json"):                   # resume after an interruption
        st = torch.load(ck + "/state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, st["adapter"])
        opt.load_state_dict(st["optim"])
        sched.load_state_dict(st["sched"])
        step = json.load(open(ck + "/meta.json"))["step"]
        if rank == 0:
            print("train: resumed at step", step, flush=True)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local]) if world > 1 else model
    # spawned workers: a forked worker can hang in the image processor's CPU ops (OpenMP state inherited from the trainer)
    dl = torch.utils.data.DataLoader(Samples(mine[bound[step]:], A.model, A.stage, A.onset_weight != 1.0, hybrid), batch_size=None,
                                     shuffle=False, num_workers=4, prefetch_factor=2, collate_fn=identity,
                                     multiprocessing_context="spawn")
    log = open(A.out + "/train_log.jsonl", "a") if rank == 0 else None
    model.train()
    t0, start, stats = time.time(), step, np.zeros(6)
    for j, b in enumerate(dl, bound[step]):
        last = j + 1 == bound[step + 1]
        lab = b["labels"].to(dev)
        keep = (lab[1:] != -100).nonzero()[:, 0]           # positions whose next token is learned
        kw = dict(input_ids=b["input_ids"].to(dev)[None], attention_mask=b["attention_mask"].to(dev)[None],
                  pixel_values=b["pixel_values"].to(dev, torch.bfloat16), image_grid_thw=b["image_grid_thw"].to(dev))
        if "mm_token_type_ids" in b:
            kw["mm_token_type_ids"] = b["mm_token_type_ids"].to(dev)[None]
        ctx = ddp.no_sync() if (world > 1 and not last) else torch.enable_grad()
        kl_sum = n_kl = 0
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            anc = b["anchored"].to(dev) - 1 if len(b["anchored"]) and len(keep) else None   # positions predicting them
            if anc is not None:                             # the reference: the adapters off, same sequence
                with torch.no_grad(), model.disable_adapter():
                    ref_logp = torch.log_softmax(model(logits_to_keep=anc, **kw).logits[0].float(), -1)
            if len(keep) == 0:
                loss, n = ddp(logits_to_keep=1, **kw).logits.float().sum() * 0.0, 0
            else:
                at = keep if anc is None else torch.cat([keep, anc]).unique()
                logits = ddp(logits_to_keep=at, **kw).logits[0]
                if anc is not None:
                    anc_logits, logits = logits[torch.isin(at, anc)], logits[torch.isin(at, keep)]
                ce = torch.nn.functional.cross_entropy(logits.float(), lab[keep + 1], reduction="none")
                if len(b["onset"]):                         # the onset answers' decision tokens
                    m = torch.isin(keep + 1, b["onset"].to(dev))
                    assert int(m.sum()) == len(b["onset"]), (int(m.sum()), len(b["onset"]))
                    ce = torch.where(m, ce * A.onset_weight, ce)
                loss, n = ce.sum(), len(keep)
                if anc is not None:                         # forward KL(start model || model) per anchored decision
                    logp = torch.log_softmax(anc_logits.float(), -1)
                    kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
                    loss = loss + A.anchor_weight * kl.mean() * n
                    kl_sum, n_kl = kl.sum().item(), len(kl)
            (loss * world).backward()                       # DDP averages over the ranks; x world gives their sum
        stats += [loss.item(), n, kw["input_ids"].shape[1], 0 if b["dummy"] else 1, kl_sum, n_kl]
        del kw, lab, loss
        if not last:
            continue
        tot = torch.tensor(stats, device=dev, dtype=torch.float64)
        dist.all_reduce(tot)
        n_learned = max(1.0, tot[1].item())
        for p in params:
            if p.grad is not None:
                p.grad.div_(n_learned)                      # the mean over the step's learned tokens
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        stats[:] = 0
        if rank == 0:
            row = dict(step=step, steps=n_steps, loss=round(tot[0].item() / n_learned, 5), lr=sched.get_last_lr()[0],
                       grad_norm=round(float(gn), 4), tokens=int(tot[2].item()), learned=int(n_learned), records=int(tot[3].item()),
                       s_per_step=round((time.time() - t0) / (step - start), 2))
            if A.stage == "round":
                row.update(anchored=int(tot[5].item()), anchor_kl=round(tot[4].item() / max(1.0, tot[5].item()), 6))
            print("train:", json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % CKPT_EVERY == 0 and step < n_steps:
                os.makedirs(ck, exist_ok=True)
                torch.save(dict(adapter=get_peft_model_state_dict(model), optim=opt.state_dict(), sched=sched.state_dict()), ck + "/state.pt.tmp")
                os.replace(ck + "/state.pt.tmp", ck + "/state.pt")
                json.dump(dict(step=step), open(ck + "/meta.json", "w"))
        if step >= n_steps:
            break
    if rank == 0:
        model.save_pretrained(A.out + "/adapter")
        json.dump(dict(vars(A), n_records=n_distinct, steps=n_steps, world=world, batch=BATCH, lr=LR, lora_r=LORA_R,
                       lora_alpha=LORA_ALPHA, target=TARGET), open(A.out + "/adapter/run.json", "w"), indent=1)
        save_merged(model, A.model, A.out + "/merged")
        print("train: done", A.out, flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
