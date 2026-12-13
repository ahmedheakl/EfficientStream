"""The Qwen3.5 model of EfficientStream-0.8B / -2B as the streaming loop uses it: loading, one second of video through the
vision tower, and a prefill on a KV cache from a given M-RoPE position. Plus fork(), a copy-on-write copy of a cache.

The model is hybrid: a few layers are full attention (a KV cache that grows with every token), the others are gated
DeltaNet layers (a fixed-size conv window and recurrent state per layer, updated in place). transformers' DynamicCache
holds both and continues the gated DeltaNet state over a multi-token append (each second, and each question, is one).
This needs transformers 5.14.1 (requirements/small.txt): earlier versions restart that state at every prefill.
"""
import copy
from dataclasses import dataclass

import numpy as np
import torch

from .prompts import ANSWER_BLOCKED_TOKENS

MIN_PIXELS = 3136   # the smallest frame (in pixels) smart_resize gives


def fork(cache):
    """A copy of the cache that the original's later updates leave alone: attention KV shared (an append concatenates
    into new tensors, an eviction slices), the gated-delta layers' conv and recurrent states copied (they are updated
    in place)."""
    new = copy.copy(cache)
    new.layers = []
    for layer in cache.layers:
        c = copy.copy(layer)
        for name in ("conv_states", "recurrent_states"):
            v = getattr(layer, name, None)
            if isinstance(v, dict):
                setattr(c, name, {k: t.clone() if torch.is_tensor(t) else t for k, t in v.items()})
            elif torch.is_tensor(v):
                setattr(c, name, v.clone())
        for name in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state",
                     "conv_kernel_size"):
            if isinstance(getattr(layer, name, None), dict):
                setattr(c, name, dict(getattr(layer, name)))
        new.layers.append(c)
    return new


def mrope(ids, grids, start, pads):
    """M-RoPE positions [3, len(ids)] from `start`, and the next free position. Text: the same position on all three
    axes, one per token. A run of vision pads (`pads`: the video and image pad ids) of rows x cols tokens: time = its first
    position, row and column added; the next text starts max(rows, cols) later. grids: (rows, cols) per run, in order."""
    t, h, w, p, gi, i = [], [], [], start, 0, 0
    while i < len(ids):
        if ids[i] in pads:
            rows, cols = grids[gi]
            gi += 1
            for r in range(rows):
                for c in range(cols):
                    t.append(p); h.append(p + r); w.append(p + c)
            i += rows * cols
            p += max(rows, cols)
        else:
            t.append(p); h.append(p); w.append(p)
            i += 1
            p += 1
    assert gi == len(grids), f"{gi} vision runs in the text for {len(grids)} grids"
    return torch.tensor([t, h, w]), p


@dataclass
class Second:
    """One second of video through the vision tower: the turn's text (video pads expanded), its 2-frame blocks' grids
    (rows, cols) and features [tokens, hidden]."""
    second: int
    visual: str
    grids: list
    feats: torch.Tensor


class Model:
    def __init__(self, path, attn):
        """The checkpoint at `path` in bfloat16 on the GPU; `attn`: transformers' attn_implementation."""
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path)
        self.device = "cuda"
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attn)
        self.model = self.model.to(self.device).eval()
        self.lm, self.head = self.model.model.language_model, self.model.lm_head
        tok = self.tok = self.proc.tokenizer
        self.video_pad, self.image_pad = (tok.convert_tokens_to_ids(t) for t in ("<|video_pad|>", "<|image_pad|>"))
        self.eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.silence = tok.convert_tokens_to_ids("</Silence>")
        self.blocked = [tok.convert_tokens_to_ids(t) for t in ANSWER_BLOCKED_TOKENS]
        assert tok.unk_token_id not in self.blocked, self.blocked
        self.attn_layers = [i for i, t in enumerate(self.lm.config.layer_types) if t == "full_attention"]
        self.merge = int(self.proc.video_processor.merge_size)

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        text = self.tok.decode(ids, skip_special_tokens=False)
        for end in ("<|im_end|>", "<|endoftext|>"):
            text = text.split(end)[0]
        return text.strip()

    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.lm.config)

    @torch.inference_mode()
    def second(self, frames, times, a, max_pixels):
        """Second `a` of the video (its PIL frames and their times) as the model was trained on it: frames resized
        (smart_resize within MIN_PIXELS and `max_pixels`), grouped into 2-frame temporal blocks (the last frame repeated
        to fill a block), each block with its time label, then the second's range."""
        import torchvision.transforms.functional as TF
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        vp = self.proc.video_processor
        T = int(vp.temporal_patch_size)
        frames, times = list(frames), list(times)
        while len(frames) % T:
            frames.append(frames[-1]); times.append(times[-1])
        vt = torch.stack([torch.from_numpy(np.array(x.convert("RGB"))).permute(2, 0, 1) for x in frames])
        f = int(self.proc.image_processor.patch_size) * self.merge
        h, w = smart_resize(vt.shape[-2], vt.shape[-1], factor=f, min_pixels=MIN_PIXELS, max_pixels=max_pixels)
        vt = TF.resize(vt, [h, w], interpolation=TF.InterpolationMode.BICUBIC)
        out = vp(videos=[vt], do_sample_frames=False, do_resize=False, return_tensors="pt")
        g = out["video_grid_thw"]
        rows, cols = int(g[0, 1]) // self.merge, int(g[0, 2]) // self.merge
        feats = self.model.model.get_video_features(out["pixel_values_videos"].to(self.device, self.model.dtype),
                                                    g.to(self.device)).pooler_output
        feats = torch.cat(list(feats))
        block = "<|vision_start|>" + "<|video_pad|>" * (rows * cols) + "<|vision_end|>"
        visual = "".join(f"<{sum(times[i:i + T]) / T:.1f} seconds>" + block for i in range(0, len(times), T))
        visual += f"<{a:.1f}-{a + 1:.1f} seconds>"
        return Second(a, visual, [(rows, cols)] * (len(frames) // T), feats)

    @torch.inference_mode()
    def forward(self, ids, cache, position, grids=(), feats=None):
        """Prefills `ids` on `cache` from M-RoPE position `position`: the last token's logits and the next position.
        Vision pads take `feats` in order. The attention mask works in cache indices (the cache's length onwards), the
        rotary embedding in positions, so the two can differ after an eviction."""
        pos3, nxt = mrope(ids, list(grids), position, (self.video_pad, self.image_pad))
        x = torch.tensor(ids, device=self.device)
        emb = self.lm.embed_tokens(x)
        if feats is not None:
            emb[(x == self.video_pad) | (x == self.image_pad)] = feats.to(emb.dtype)
        past = cache.get_seq_length()
        index = torch.arange(past, past + len(ids))
        position_ids = torch.cat([index[None], pos3]).unsqueeze(1).to(self.device)   # [4, 1, n]: cache index; t, h, w
        out = self.lm(inputs_embeds=emb[None], position_ids=position_ids, past_key_values=cache, use_cache=True)
        return self.head(out.last_hidden_state[:, -1]).float()[0], nxt
