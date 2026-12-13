"""The harness's caption stream with a key/value cache kept between its one-second updates.

The OneStreamer harness (onestreamer/caption_video.py, VideoCaptionSession) rebuilds its prompt at every update: the
vision tower re-encodes all 128 frames of the window (32 seconds at 4 fps) and the language model re-reads the whole
context. This session keeps the keys and values of the context in a cache instead: an update encodes only its own
frames and prefills only its own tokens; when the window is full, the oldest second (its frame tokens and its answer)
is cut out of the cache and nothing is recomputed.

Token layout of the cache (the harness's prompt text, as long as nothing has been evicted):
  [system + user header] v1 [instruction + assistant header] a1 [<|im_end|> user header] v2 [<|im_end|> assistant header] a2 ...
The system prompt, the instruction and the structural tokens around the first second are never evicted. Evicting
second k >= 2 removes v_k, its headers and a_k; evicting second 1 removes v_1 and a_1.

Positions: after an eviction the remaining tokens are renumbered to be contiguous, as if the evicted second had never
been there (the harness's rebuilt prompt also starts at position 0 every second). Cached keys carry their rotary
position, so the keys of every token behind an evicted second are rotated back by its span. A rotation always starts
from the key as first computed (kept in float32), so a key is rounded to bfloat16 at most twice, however many
evictions it goes through.

What differs from the harness once the window is full: the cached keys and values of the remaining seconds were
computed while the evicted second was still visible (the harness recomputes them without it), and the instruction
stays where it was (the harness moves it behind the new oldest second).

install() makes the harness use this session: it replaces onestreamer.caption_video.VideoCaptionSession.
"""
import torch
import onestreamer.caption_video as cv

IM_END, NL = "<|im_end|>", "\n"
USER, ASSISTANT = "<|im_start|>user\n", "<|im_start|>assistant\n"
PINNED, STREAM_END = -1, -2       # token tags: never evicted / the <STREAM_END> turn; tag k >= 1: belongs to second k


class KVCaptionSession(cv.VideoCaptionSession):
    def __init__(self, engine, sample, config):
        super().__init__(engine, sample, config)
        self.inv_freq = engine.model.model.language_model.rotary_emb.inv_freq.float()
        self.tok = engine.processor.tokenizer
        self.eos = {self.tok.convert_tokens_to_ids(IM_END), self.tok.eos_token_id}
        before, after = self.protocol.instruction.split("<VIDEO_CONTEXT>")
        self.prefix_text = "<|im_start|>system\n" + self.protocol.system + IM_END + NL + USER + before
        self.instruction_text = after + IM_END + NL + ASSISTANT
        self.cache = None
        self.tags = []          # one tag per cached token
        self.p0 = []            # the current position (first rotary row) of every cached token
        self.next_pos = 0
        self.live = []          # the seconds in the cache, oldest first (seconds are numbered from 1)
        self.second = 0
        # keys as first computed (float32, one tensor per layer), how far each of those tokens has moved since, and
        # how many tokens they cover
        self.korig, self.shift, self.nsync = None, None, 0

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _forward(self, ids, tags, tensors=None):
        """Prefill `ids` on top of the cache (`tensors`: the video inputs of a second); return the last logits."""
        model, dev = self.engine.model, self.engine.device
        input_ids = torch.tensor([ids], device=dev)
        kw = {}
        if tensors is not None:
            kw["pixel_values_videos"] = tensors["pixel_values_videos"].to(dev, model.dtype)
            kw["video_grid_thw"] = tensors["video_grid_thw"].to(dev)
            pos, _ = model.model.get_rope_index(input_ids, None, kw["video_grid_thw"].clone(), torch.ones_like(input_ids))
        else:
            pos = torch.arange(len(ids), device=dev).view(1, 1, -1).expand(3, 1, -1)
        pos = pos + self.next_pos
        # a fourth, contiguous row in front: the attention kernel inspects it and would take positions that jump
        # (video tokens) and do not start at 0 for several packed sequences; the rotary positions are rows 1-3
        flat = torch.arange(len(ids), device=dev).view(1, 1, -1)
        out = model(input_ids=input_ids, position_ids=torch.cat([flat, pos]), past_key_values=self.cache,
                    use_cache=True, **kw)
        self.cache = out.past_key_values
        self.tags += tags
        self.p0 += pos[0, 0].tolist()
        self.next_pos = int(pos.max()) + 1
        return out.logits[0, -1]

    def _decode(self, logits, tag):
        """Greedy decoding, as the harness (do_sample=False); the end token is not put into the cache."""
        out = []
        for _ in range(self.max_tokens):
            t = int(logits.argmax())
            if t in self.eos:
                break
            out.append(t)
            logits = self._forward([t], [tag])
        return out

    def _evict(self, tag):
        """Remove every cached token with this tag; the tokens behind them move down and their keys are rotated back."""
        dev = self.engine.device
        kept = [i for i, t in enumerate(self.tags) if t != tag]
        keep = torch.tensor(kept, device=dev)
        add, cum, run = [0] * len(self.tags), 0, None      # how far each token moves down
        for i, t in enumerate(self.tags):
            if t == tag:
                run = self.p0[i] if run is None else run
            else:
                if run is not None:
                    cum += self.p0[i] - run; run = None
                add[i] = cum
        tail = self.next_pos - run if run is not None else 0     # removed tokens at the very end
        if cum:
            new = len(self.tags) - self.nsync
            addt = torch.tensor(add, device=dev, dtype=torch.float32)
            self.shift = addt if self.shift is None else torch.cat([self.shift, torch.zeros(new, device=dev)]) + addt
            self.shift = self.shift.index_select(0, keep)
            ang = self.shift[:, None] * self.inv_freq[None, :]
            cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
            korig = []
            r, h = cos.shape[-1], cos.shape[-1] // 2       # the rotary dimensions of a key
            for j, layer in enumerate(self.cache.layers):
                k0 = layer.keys[:, :, self.nsync:].float()
                k = k0 if self.korig is None else torch.cat([self.korig[j], k0], 2)
                k = k.index_select(2, keep); korig.append(k)
                kr = k[..., :r]
                layer.keys = torch.cat([kr * cos - torch.cat([-kr[..., h:], kr[..., :h]], -1) * sin, k[..., r:]], -1).to(layer.values.dtype)
                layer.values = layer.values.index_select(2, keep)
            self.korig, self.nsync = korig, len(kept)
        else:                                              # only the last tokens go (the <STREAM_END> turn): nothing moves
            for layer in self.cache.layers:
                layer.keys = layer.keys.index_select(2, keep)
                layer.values = layer.values.index_select(2, keep)
        self.p0 = [self.p0[i] - add[i] for i in kept]
        self.next_pos -= cum + tail
        self.tags = [t for t in self.tags if t != tag]

    def _append_turn(self, turn, k, first):
        """Prefill the tokens of second k (and what the chat template puts before it); return the last logits."""
        if first:
            ids = self._ids(self.prefix_text); tags = [PINNED] * len(ids)
            v = self._ids(turn["visual"]); ids += v; tags += [k] * len(v)
            i = self._ids(self.instruction_text); ids += i; tags += [PINNED] * len(i)
        else:
            head = self._ids(IM_END + NL + USER)            # closes the previous second's answer: evicted with it,
            prev = self.live[-1]                           # except after second 1
            ids = list(head); tags = [PINNED if prev == 1 else prev] * len(head)
            v = self._ids(turn["visual"] + IM_END + NL + ASSISTANT); ids += v; tags += [k] * len(v)
        self.live.append(k)
        return self._forward(ids, tags, turn["tensors"])

    def step(self, update, round_idx):
        turn = self.encode(update)
        self.second += 1
        k = self.second
        self.history.append(turn)
        full = len(self.history) > self.max_rounds
        self.history = self.history[-self.max_rounds:]
        with torch.inference_mode():
            if self.cache is None:
                logits = self._append_turn(turn, k, first=True)
            else:
                if full:
                    self._evict(self.live.pop(0))
                logits = self._append_turn(turn, k, first=False)
            self.last_input_tokens = len(self.tags)
            out = self._decode(logits, k)
        self._data = {}
        self._last_answer = self.engine._strip_end_tokens(self.tok.decode(out, skip_special_tokens=False))
        turn["answer"] = self._last_answer
        return self._last_answer

    def finish_boundary(self):
        """The <STREAM_END> turn: generated on top of the cache and removed again (the harness does not keep it either)."""
        with torch.inference_mode():
            ids = self._ids(IM_END + NL + USER + "<STREAM_END>" + IM_END + NL + ASSISTANT)
            pos = self.next_pos
            out = self._decode(self._forward(ids, [STREAM_END] * len(ids)), STREAM_END)
            self._evict(STREAM_END)
            self.next_pos = pos
        return self.engine._strip_end_tokens(self.tok.decode(out, skip_special_tokens=False))


def install():
    cv.VideoCaptionSession = KVCaptionSession
