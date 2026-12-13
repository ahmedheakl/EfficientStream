"""The streaming loop of EfficientStream-0.8B / -2B, and the answer to a question asked on it.

CaptionStream: once a second, the second's frames go in as one user turn and the model answers </Silence>, </Observe> +
  a caption, or </Summary> + a summary of a finished segment. One KV cache is kept for the whole video: each second
  prefills only its own turn, and the answer's tokens go into the same cache as they are generated.
  - Window: the attention layers keep the last `window` seconds and the first turn (system prompt, instruction, first
    second). An older second is cut out of them: its keys and values go to the KVStore first, and every later token
    moves down to close the gap (its key rotated back by as many positions). The gated DeltaNet layers keep their state
    over everything seen.
  - Resolution: the newest second goes in at source pixels. When the next second comes it is taken out again (the cache
    from before it is put back) and prefilled at the capped resolution with the answer it had, without generating.
  - Repeats: once a caption's first REPEAT_TOKENS tokens (time stamps left out) equal those of the previous caption, the
    caption is dropped: the cache goes back to where the answer started and the second counts as </Silence>.
KVStore: per second cut from the window, the keys and values of the attention layers (fp16, CPU), their M-RoPE positions,
  and the span of the turn's visual part (time labels and video blocks).
answer(): a question on a new cache: the system prompt, the caption memory, the retrieved seconds' visual parts from the
  store (read back at 4 or 8 bits, keys rotated to their new positions; only the attention layers see them), the
  window's seconds prefilled from the vision features the stream already has, and the question; greedy decoding.
"""
import time

import torch

from streaming_qwen.memory import caption_body
from streaming_qwen.model import fork, mrope
from streaming_qwen.prompts import CAPTION_INSTRUCTION, CAPTION_SYSTEM, RETRIEVED_POSTAMBLE, RETRIEVED_PREAMBLE

ATTENTION = "es_sdpa"     # the language model's attention, see register()
MAX_CAPTION_TOKENS = 128  # longest answer of the caption stream
REPEAT_TOKENS = 6         # a caption whose first REPEAT_TOKENS tokens repeat the previous caption's is dropped


def register():
    """Registers transformers' SDPA attention and its causal mask under the name ATTENTION (pass it to Model's attn)."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    AttentionInterface.register(ATTENTION, sdpa_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(ATTENTION, sdpa_mask)


def _rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)


def rerotate(m, k, shift):
    """Keys k [kv heads, n, head dim] (after RoPE) as if their positions were moved by `shift` (a tensor, one per key)
    on the three M-RoPE axes: one more rotation by the shift (rotations compose); only the rotary dims change."""
    delta = shift.to(k.device, torch.float32).expand(3, 1, -1).contiguous()
    cos, sin = m.lm.rotary_emb(k.float(), delta)           # [1, n, rotary dims]
    r = cos.shape[-1]
    kr = k[..., :r].float()
    out = kr * cos[0] + _rotate_half(kr) * sin[0]
    return torch.cat([out.to(k.dtype), k[..., r:]], dim=-1)


def quant(x, bits, dim):
    """Symmetric round-to-nearest quantization of x along `dim` (one scale per slice), returned dequantized."""
    q = 2 ** (bits - 1) - 1
    s = x.float().abs().amax(dim=dim, keepdim=True).clamp_min(1e-6) / q
    return ((x.float() / s).round().clamp(-q, q) * s).to(x.dtype)


class KVStore:
    """The seconds cut from the window: second -> dict(k, v, pos, span). k, v: per attention layer [kv heads, tokens,
    head dim] in fp16 on the CPU (keys after RoPE); pos: the tokens' M-RoPE positions [3, tokens]; span: the turn's
    visual part (after the user header, up to its first <|im_end|>)."""

    def __init__(self):
        self.seconds = {}

    def add(self, second, keys, values, ids, pos, user, im_end):
        end = next((j for j in range(user, len(ids)) if ids[j] == im_end), len(ids))
        self.seconds[second] = dict(k=[k.to(torch.float16).cpu() for k in keys],
                                    v=[v.to(torch.float16).cpu() for v in values], pos=pos, span=(user, end))

    def mb(self):
        return sum(sum(x.numel() * x.element_size() for x in e["k"] + e["v"]) for e in self.seconds.values()) / 2 ** 20


class CaptionStream:
    """The caption stream of one video, with its KV store (see above). update() once a second."""

    def __init__(self, model, window):
        self.m, self.window = model, window
        self.cache, self.position, self.pending = None, 0, ""   # pending: the newest answer when it is not in the cache yet
        self.turns = []                                          # (second, cache index of its turn's first token)
        self.tok, self.pos = [], torch.zeros(3, 0, dtype=torch.int64)   # the cache's token ids and M-RoPE positions
        self.store = KVStore()
        self.k0, self.moved = [torch.zeros(0) for _ in model.attn_layers], torch.zeros(0)   # see _shrink
        self.back = self.back_km = self.redo = None             # see update
        self.last_caption, self.rolled, self.captions = None, 0, 0   # the last caption's body; captions dropped, written

    def _prefill(self, ids, grids=(), feats=None):
        """`ids` into the stream's cache from its position, their token ids and positions noted; the last logits."""
        self.tok += list(ids)
        self.pos = torch.cat([self.pos, mrope(ids, list(grids), self.position, (self.m.video_pad, self.m.image_pad))[0]], 1)
        logits, self.position = self.m.forward(ids, self.cache, self.position, grids, feats)
        return logits

    def _turn(self, sec):
        """The next turn's token ids (the first turn carries the system prompt), the second noted in self.turns."""
        m = self.m
        if self.cache is None:
            self.cache, self.position = m.new_cache(), 0
            text = (f"<|im_start|>system\n{CAPTION_SYSTEM}<|im_end|>\n<|im_start|>user\n"
                    f"{CAPTION_INSTRUCTION.replace('<VIDEO_CONTEXT>', sec.visual)}<|im_end|>\n<|im_start|>assistant\n")
            self.turns.append((sec.second, 0))
        else:
            close = self.pending + "<|im_end|>\n"
            self.turns.append((sec.second, self.cache.get_seq_length() + len(m.ids(close))))
            text = close + f"<|im_start|>user\n{sec.visual}<|im_end|>\n<|im_start|>assistant\n"
        self.pending = ""
        return m.ids(text)

    def _body(self, gen):
        """A caption's tokens without its tag and time stamps."""
        text = self.m.decode(gen)
        return self.m.ids(caption_body(text.partition(">")[2])) if ">" in text else []

    @torch.inference_mode()
    def update(self, low, high):
        """One second, given twice (model.Second): at the capped resolution (`low`) and at source pixels (`high`).
        The previous second is first put back at its capped resolution with its answer and the oldest second cut when
        due; then `high` goes in and is answered. Returns the answer."""
        m = self.m
        if self.back is not None:
            last, said, pending = self.redo
            self.cache, self.position, n, p, self.pending = self.back
            self.k0, self.moved = list(self.back_km[0]), self.back_km[1]   # _shrink's state rolls back with the cache
            self.turns.pop(); self.tok, self.pos = self.tok[:n], self.pos[:, :p]
            self._prefill(self._turn(last), last.grids, last.feats)
            if said:
                self._prefill(said)
            self.pending = pending
            if len(self.turns) > self.window + 1:
                self._evict_oldest()
        self.back = (None if self.cache is None else fork(self.cache), self.position, len(self.tok), self.pos.shape[1],
                     self.pending)
        self.back_km = (list(self.k0), self.moved)
        logits = self._prefill(self._turn(high), high.grids, high.feats)
        gen, cur, base, checked = [], int(logits.argmax()), None, False
        if cur != m.silence and cur not in m.eos:           # where the answer starts, to go back to on a repeat
            base = (fork(self.cache), self.position, len(self.tok), self.pos.shape[1])
        while cur not in m.eos and len(gen) < MAX_CAPTION_TOKENS:
            gen.append(cur)
            if len(gen) == 1 and cur == m.silence:          # a one-token answer: prefilled with the next turn
                self.pending = m.decode([cur]); break
            cur = int(self._prefill([cur]).argmax())
            if not checked and self.last_caption is not None:
                b = self._body(gen)
                if len(b) >= REPEAT_TOKENS:
                    checked = True
                    if b[:REPEAT_TOKENS] == self.last_caption[:REPEAT_TOKENS]:
                        self.cache, self.position = base[0], base[1]
                        self.tok, self.pos = self.tok[:base[2]], self.pos[:, :base[3]]
                        self.rolled += 1; gen = [m.silence]; self.pending = m.decode(gen); break
        answer = m.decode(gen)
        if gen and gen[0] != m.silence:
            self.captions += 1; b = self._body(gen)
            if b:
                self.last_caption = b
        self.redo = (low, [] if gen[:1] == [m.silence] else gen, self.pending)
        return answer

    def _evict_oldest(self):
        """The turns after the first, up to the last `window`, leave the attention layers, stored first."""
        keep = len(self.turns) - self.window
        if keep <= 1:
            return
        a, b = self.turns[1][1], self.turns[keep][1]
        for j in range(1, keep):
            self._store(j)
        self._cut(a, b)
        self.turns = [self.turns[0]] + [(s, i - (b - a)) for s, i in self.turns[keep:]]

    def _store(self, j):
        L = self.m.attn_layers
        s, x, y = self.turns[j][0], self.turns[j][1], self.turns[j + 1][1]
        self.store.add(s, [self.cache.layers[i].keys[0, :, x:y].clone() for i in L],
                       [self.cache.layers[i].values[0, :, x:y].clone() for i in L], self.tok[x:y],
                       pos=self.pos[:, x:y].clone(), user=len(self.m.ids("<|im_start|>user\n")),
                       im_end=self.m.tok.convert_tokens_to_ids("<|im_end|>"))

    def _cut(self, a, b):
        """Tokens [a, b) leave the attention layers; the tokens behind them move down to close the gap."""
        span = int(self.pos[0, b] - self.pos[0, a])
        self._shrink(a, b, span)
        self.tok = self.tok[:a] + self.tok[b:]
        self.pos = torch.cat([self.pos[:, :a], self.pos[:, b:] - span], 1)
        self.position -= span

    def _shrink(self, a, b, span):
        """Tokens [a, b) leave the attention layers and every token behind them moves down by `span` positions: their
        keys are rotated by -span (the gated-delta layers have no keys and carry their state on). A rotation starts from
        a float32 copy of the key as first computed (k0, `moved` = how far it has moved since), so a key is rounded to
        bfloat16 at most twice however many evictions it lives through. New tensors only: forks share the attention KV."""
        L = [self.cache.layers[i] for i in self.m.attn_layers]
        n, dev = L[0].keys.shape[-2], L[0].keys.device
        for li, layer in enumerate(L):
            done = self.k0[li].shape[1] if self.k0[li].numel() else 0
            k = layer.keys[0, :, done:].float()
            self.k0[li] = torch.cat([self.k0[li], k], 1) if done else k
            self.k0[li] = torch.cat([self.k0[li][:, :a], self.k0[li][:, b:]], 1)
            layer.values = torch.cat([layer.values[..., :a, :], layer.values[..., b:, :]], dim=-2)
        new = torch.zeros(n, device=dev)
        new[:self.moved.numel()] = self.moved.to(dev)
        self.moved = torch.cat([new[:a], new[b:] - span])
        for li, layer in enumerate(L):
            rotated = rerotate(self.m, self.k0[li][:, a:], self.moved[a:])[None].to(layer.keys.dtype)
            layer.keys = torch.cat([layer.keys[..., :a, :], rotated], dim=-2)


@torch.inference_mode()
def answer(m, recent, store, seconds, memory, question, system, max_new_tokens, bits):
    """The answer to `question` on a new cache: the `system` prompt, the `memory` text, the stored `seconds` (their
    visual parts read back at `bits` bits: keys one scale per channel over the second's tokens, values one scale per
    token; placed one after the other, keys rotated to their new positions), the window's seconds `recent`
    (model.Second, prefilled from their vision features), the question. Greedy; the first token may not be one of
    m.blocked."""
    c = m.new_cache(); t0 = time.time()
    ids_a = m.ids(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{memory}{RETRIEVED_PREAMBLE}")
    _, pos = m.forward(ids_a, c, 0)
    parts, n = [], 0
    for s in sorted(seconds):
        e = store.seconds[s]; a, b = e["span"]; P = e["pos"][:, a:b]
        shift = pos - int(P.min())
        parts.append((e, a, b, shift)); pos = int(P.max()) + shift + 1
    for li, i in enumerate(m.attn_layers if parts else []):
        L = c.layers[i]
        kv = [(quant(e["k"][li][:, a:b], bits, 1), quant(e["v"][li][:, a:b], bits, 2)) for e, a, b, _ in parts]
        shifts = torch.cat([torch.full((k.shape[1],), float(p[3])) for (k, _), p in zip(kv, parts)])
        K = rerotate(m, torch.cat([k for k, _ in kv], 1).to(L.keys.device), shifts)
        L.keys = torch.cat([L.keys, K[None].to(L.keys.dtype)], dim=-2)
        L.values = torch.cat([L.values, torch.cat([v for _, v in kv], 1).to(L.values.device, L.values.dtype)[None]], dim=-2)
        n = K.shape[1]
    tail = "".join(s.visual for s in recent) + RETRIEVED_POSTAMBLE + "\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
    grids = [g for s in recent for g in s.grids]
    feats = torch.cat([s.feats for s in recent]) if recent else None
    ids_b = m.ids(tail)
    logits, position = m.forward(ids_b, c, pos, grids, feats)
    logits[m.blocked] = -1e9
    cur = int(logits.argmax()); ttft = time.time() - t0
    gen = []
    while cur not in m.eos and len(gen) < max_new_tokens:
        gen.append(cur)
        logits, position = m.forward([cur], c, position)
        cur = int(logits.argmax())
    text = m.decode(gen)
    for tag in ("</Response>", "Overall Summary:"):
        if text.startswith(tag):
            text = text[len(tag):].strip()
    return dict(answer=text, ttft=ttft, total=time.time() - t0, prompt_tokens=len(ids_a) + len(ids_b), spliced=n)
