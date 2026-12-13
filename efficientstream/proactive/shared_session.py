"""KV-cached streaming sessions for proactive mode.

The evaluation harness (OneStreamer's Eval/) streams a video in rounds and, every round, renders and prefills its whole
window again: the system prompt, the question, the frames of the recent rounds with their time tags, and the model's
answers to them. The sessions here keep the keys and values in a cache instead. A round prefills only its own tokens.
When the window is full, the oldest round (its frames and its answer) is cut out of the cache, and the tokens behind it
move down to contiguous positions, where the harness's re-render puts them: their keys are rotated back by the removed
span (all three M-RoPE rows move by the same amount, so one rotation per frequency is exact). An answer stays in the cache
as the harness renders it in the next round, its stripped text re-tokenized: the generated tokens are kept when they equal
that (the usual case, e.g. </Silence>) and replaced by it otherwise. Decoding follows the harness: greedy at temperature 0,
else temperature, top-k and top-p sampling.

Qwen3.5 (the 2B and 0.8B models) is a hybrid: most of its layers are gated-delta (linear-attention) layers with one running
state each instead of per-token keys and values. These states keep everything they have seen, so an evicted round leaves
only the full-attention layers' caches, where only the rotary part of the keys is re-rotated. Where tokens are taken back
rather than aged out (a replaced answer), the gated-delta states are restored from a snapshot.

KVCache          the cache machinery, also used by ovot_session.py (OVO-Timing).
make_kv_shared   the KV-cached subclass of the harness's Proactive_Eval/shared/inference_fast.StreamingSession, the session
                 of OmniMMI proactive alerting and ProactiveVideoQA; sitecustomize.py swaps it in.
"""
import torch

IM_END, NL = "<|im_end|>", "\n"


class KVCache:
    """Cache machinery for a subclass of a harness session (it reads self.engine, self.temperature, self.max_tokens).

    Every cached token has a tag: -1 for the pinned prefix (system prompt and question), the round index for the tokens of
    a round (its user turn, its answer, and the answer's closing <|im_end|>\\n, which is prefilled with the next round)."""

    def _kv_setup(self, top_k, top_p):
        engine = self.engine
        self.tokenizer = engine.processor.tokenizer
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.eos_ids = {self.tokenizer.convert_tokens_to_ids(IM_END), self.tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        self.inv_freq = engine.model.model.language_model.rotary_emb.inv_freq.float()
        self.rot_dims = 2 * self.inv_freq.numel()     # the rotary part of a key head (Qwen3.5: partial rotary)
        self.hybrid = getattr(engine.model.config, "model_type", "") == "qwen3_5"   # gated-delta layers beside attention
        self.patches_per_token = int(engine.processor.image_processor.merge_size) ** 2
        self.sampling_top_k, self.sampling_top_p = top_k, top_p
        self._kv_reset()

    def _kv_reset(self):
        self.cache = None
        self.tags = []            # one per cached token
        self.positions = []       # each cached token's temporal M-RoPE position (the first of the three rows)
        self.next_pos = 0         # the position of the next token
        self.base_keys = None     # per attention layer: float32 keys as computed, for the first n_base cached tokens
        self.shifts = None        # how far each of these n_base tokens has moved down since
        self.n_base = 0
        self.rounds = []          # the rounds in the cache, oldest first
        self.open_round = None    # the round whose answer still needs its closing <|im_end|>\n

    def _encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _forward(self, ids, tags, images=None):
        """Prefill ids on top of the cache, tagged with tags; return the last token's logits (float32)."""
        model, dev = self.engine.model, self.engine.device
        input_ids = torch.tensor([ids], device=dev)
        kw = {}
        if images is not None:
            kw["pixel_values"] = images["pixel_values"].to(dev, model.dtype)
            kw["image_grid_thw"] = images["image_grid_thw"].to(dev)
            if self.hybrid:                                 # Qwen3.5: modality types (text 0, image 1) locate the frames
                kw["mm_token_type_ids"] = (input_ids == self.image_pad_id).int()
                pos, _ = model.model.get_rope_index(input_ids, kw["mm_token_type_ids"], kw["image_grid_thw"].clone())
            else:
                pos, _ = model.model.get_rope_index(input_ids, kw["image_grid_thw"].clone(), None, torch.ones_like(input_ids))
        else:
            pos = torch.arange(len(ids), device=dev).view(1, 1, -1).expand(3, 1, -1)
        pos = pos + self.next_pos
        # position_ids: a plain 0..n-1 row (the text positions for the attention mask and kernel), then the M-RoPE rows
        ramp = torch.arange(len(ids), device=dev).view(1, 1, -1)
        out = model(input_ids=input_ids, position_ids=torch.cat([ramp, pos]), past_key_values=self.cache, use_cache=True,
                    logits_to_keep=1, **kw)
        self.cache = out.past_key_values
        self.tags += tags
        self.positions += pos[0, 0].tolist()
        self.next_pos = int(pos.max()) + 1
        return out.logits[0, -1].float()

    def _attention_layers(self):
        """The cache layers with per-token keys and values (all of Qwen3-VL's; Qwen3.5's full-attention layers)."""
        return [layer for layer in self.cache.layers if not hasattr(layer, "recurrent_states")]

    def _save_linear_states(self):
        """Copies of the gated-delta layers' conv and recurrent states (None for Qwen3-VL)."""
        if not self.hybrid or self.cache is None:
            return None
        return [(layer.conv_states[0].clone(), layer.recurrent_states[0].clone()) for layer in self.cache.layers
                if hasattr(layer, "recurrent_states")]

    def _restore_linear_states(self, saved):
        if saved:
            linear = [layer for layer in self.cache.layers if hasattr(layer, "recurrent_states")]
            for layer, (conv, recurrent) in zip(linear, saved):
                layer.conv_states[0].copy_(conv); layer.recurrent_states[0].copy_(recurrent)

    def _sample_token(self, logits):
        if self.temperature <= 0:
            return int(logits.argmax())
        logits = logits / self.temperature
        k = int(self.sampling_top_k or 0)
        if k > 0:
            logits[logits < torch.topk(logits, k).values[-1]] = -float("inf")
        p = float(self.sampling_top_p or 1.0)
        if p < 1.0:
            srt, idx = torch.sort(logits, descending=True)
            cum = srt.softmax(-1).cumsum(-1)
            drop = cum > p
            drop[1:] = drop[:-1].clone(); drop[0] = False
            logits[idx[drop]] = -float("inf")
        return int(torch.multinomial(logits.softmax(-1), 1))

    def _generate(self, logits, tag):
        """Decode from logits until an end token or max_tokens; every generated token is prefilled, tagged tag."""
        out = []
        for _ in range(self.max_tokens):
            t = self._sample_token(logits)
            if t in self.eos_ids:
                break
            out.append(t)
            logits = self._forward([t], [tag])
        return out

    def _evict(self, drop):
        """Remove every cached token whose tag satisfies drop(tag); the tokens behind a removed span move down to
        contiguous positions (their keys rotated back by the span)."""
        dev = self.engine.device
        kept = [i for i, t in enumerate(self.tags) if not drop(t)]
        keep = torch.tensor(kept, device=dev)
        moved, total, run_start = [0] * len(self.tags), 0, None     # how far each token moves down
        for i, t in enumerate(self.tags):
            if drop(t):
                run_start = self.positions[i] if run_start is None else run_start
            else:
                if run_start is not None:
                    total += self.positions[i] - run_start; run_start = None
                moved[i] = total
        tail = self.next_pos - run_start if run_start is not None else 0    # a removed span at the end of the cache
        if total:
            # Rotate from the float32 keys as computed (base_keys + the keys added since), by each token's total shift.
            n_new = len(self.tags) - self.n_base
            moved_now = torch.tensor(moved, device=dev, dtype=torch.float32)
            self.shifts = (moved_now if self.shifts is None
                           else torch.cat([self.shifts, torch.zeros(n_new, device=dev)]) + moved_now)
            self.shifts = self.shifts.index_select(0, keep)
            angles = self.shifts[:, None] * self.inv_freq[None, :]
            cos, sin = torch.cat([angles.cos()] * 2, -1), torch.cat([angles.sin()] * 2, -1)
            base_keys, rot, half = [], self.rot_dims, self.rot_dims // 2
            for j, layer in enumerate(self._attention_layers()):
                new_keys = layer.keys[:, :, self.n_base:].float()
                k = new_keys if self.base_keys is None else torch.cat([self.base_keys[j], new_keys], 2)
                k = k.index_select(2, keep); base_keys.append(k)
                x = k[..., :rot]
                x = x * cos - torch.cat([-x[..., half:], x[..., :half]], -1) * sin    # RoPE by -shift
                layer.keys = torch.cat([x, k[..., rot:]], -1).to(layer.values.dtype)
                layer.values = layer.values.index_select(2, keep)
            self.base_keys, self.n_base = base_keys, len(kept)
            self.positions = [self.positions[i] - moved[i] for i in kept]
        else:                                               # only a span at the end: nothing moves
            for layer in self._attention_layers():
                layer.keys = layer.keys.index_select(2, keep)
                layer.values = layer.values.index_select(2, keep)
            if self.base_keys is not None:
                n = min(self.n_base, len(kept))
                self.base_keys = [k[:, :, :n] for k in self.base_keys]
                self.shifts = self.shifts[:n]; self.n_base = n
            self.positions = [self.positions[i] for i in kept]
        self.next_pos -= total + tail
        self.tags = [self.tags[i] for i in kept]

    def _evict_round(self, round_idx):
        if self.open_round == round_idx:      # its closing pair is not cached yet, and now never will be
            self.open_round = None
        self._evict(lambda t: t == round_idx)

    def _close_open_round(self):
        """(ids, tags) of the previous answer's closing <|im_end|>\\n, if one is due; the start of a round's prefill."""
        ids, tags = [], []
        if self.open_round is not None:
            ids = self._encode(IM_END + NL); tags = [self.open_round] * len(ids)
            self.open_round = None
        return ids, tags

    def _answer(self, logits, round_idx):
        """Decode this round's answer from the prefill's last logits; leave in the cache the answer as the harness renders
        it in the next round (its stripped text, re-tokenized)."""
        saved = self._save_linear_states()
        out = self._generate(logits, round_idx)
        answer = self.engine._strip_end_tokens(self.tokenizer.decode(out, skip_special_tokens=False))
        ref = self._encode(answer)
        if ref != out:
            n = len(out)
            generated = [i for i, t in enumerate(self.tags) if t == round_idx][-n:] if n else []
            if generated:
                cut = set(generated)
                self.tags = [("x", t) if i in cut else t for i, t in enumerate(self.tags)]
                self._evict(lambda t: isinstance(t, tuple) and t[0] == "x")
            self._restore_linear_states(saved)              # the gated-delta states as before the answer
            if ref:
                self._forward(ref, [round_idx] * len(ref))
        self.open_round = round_idx
        return answer


def make_kv_shared(StreamingSession):
    """The KV-cached subclass of the harness's shared StreamingSession.

    The harness's window: the system prompt, then per round a user turn [frame][text] and the model's answer; the first
    turn of the window also carries the question, and when the window passes max_rounds, the oldest rounds go and the
    question moves to the new first turn. A cache cannot move text it has already encoded, so here the question is pinned
    as its own user turn after the system prompt (OVO-Timing's layout, and the training data's), and every round's turn is
    [its frame][its own text] (the time tag, and any extra text the harness adds for that round). The cache holds the same
    max_rounds frames as the harness's window. Only question_time = 0 is supported (as the harness uses it)."""

    class KVSharedSession(KVCache, StreamingSession):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._kv_setup(top_k=self.top_k, top_p=self.top_p)
            assert self.question_time == 0, "KVSharedSession: only question_time = 0"

        def reset(self):
            super().reset()
            self._kv_reset()

        def _round_text(self, round_idx):
            """The harness's user text for this round without the question, as its _to_chat_messages renders it: the
            segments around <image>, each stripped (the frame goes first)."""
            content = self._user_content(round_idx, False)
            return "".join(seg.strip() for seg in content.split("<image>") if seg.strip())

        def _prefix_text(self):
            question = "<|im_start|>user\n" + self.question + IM_END + NL if self.question else ""
            return ("<|im_start|>system\n" + self.system + IM_END + NL if self.system else "") + question

        def step(self, frame, round_idx):
            with torch.inference_mode():
                if self.cache is None:
                    prefix = self._encode(self._prefix_text())
                    self._forward(prefix, [-1] * len(prefix))
                while len(self.rounds) >= self.max_rounds:     # the harness keeps max_rounds frames when it infers
                    self._evict_round(self.rounds.pop(0))
                image = self.engine.processor.image_processor(images=[frame], return_tensors="pt")
                ids, tags = self._close_open_round()
                n_pads = int(image["image_grid_thw"][0].prod()) // self.patches_per_token
                turn = self._encode("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * n_pads + "<|vision_end|>"
                                    + self._round_text(round_idx) + IM_END + NL + "<|im_start|>assistant\n")
                ids += turn; tags += [round_idx] * len(turn)
                self.rounds.append(round_idx)
                answer = self._answer(self._forward(ids, tags, image), round_idx)
            self._last_answer = answer
            return answer

    return KVSharedSession
