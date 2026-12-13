"""OVO-Timing's streaming session with the keys and values kept between rounds.

The harness's session (VLMEvalKit vlmeval/vlm/qwen3_ovotiming/inference_fast.py, StreamingSession) renders and prefills its
whole window every round: the system prompt, the question, and the latest rounds of 4 frames (224 px) each, at most
max_num_frames frames, with the model's answers. KVStreamingSession keeps the window in a cache (shared_session.KVCache):
a round prefills only its own frames and text, and when the window would hold more than max_num_frames frames, the oldest
rounds are cut out of the cache before the new one is added, as the harness trims its window before it infers. The token
text is the harness's chat template, written out piece by piece.

Cache layout: [system + question] pinned | per round: the user turn (time tags and frames), the assistant header, the
answer, and the answer's closing <|im_end|>\\n (prefilled at the start of the next round, but part of this round).
ovo_timing.py swaps this class in for the harness's StreamingSession.
"""
import torch
from vlmeval.vlm.qwen3_ovotiming.inference_fast import StreamingSession

from shared_session import IM_END, NL, KVCache


class KVStreamingSession(KVCache, StreamingSession):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        options = self.engine.generation_options
        self._kv_setup(top_k=options.get("top_k"), top_p=options.get("top_p"))

    def reset(self):
        super().reset()
        self._kv_reset()

    def _round_text(self, time_secs, grids):
        """A round's user turn: per frame, its time tag and its image tokens."""
        parts = [f"<{lo:.3f}s-{hi:.3f}s><|vision_start|>" + "<|image_pad|>" * (int(g.prod()) // self.patches_per_token)
                 + "<|vision_end|>" for (lo, hi), g in zip(time_secs, grids)]
        return "<|im_start|>user\n" + "".join(parts) + IM_END + NL

    def step_frames(self, frames, time_secs, round_idx):
        frames = list(frames)
        with torch.inference_mode():
            if self.cache is None:
                question = "<|im_start|>user\n" + self.question + IM_END + NL if self.question else ""
                prefix = self._encode("<|im_start|>system\n" + (self.system or "") + IM_END + NL + question)
                self._forward(prefix, [-1] * len(prefix))
            n_frames = sum(n for _, n in self.rounds) + len(frames)
            while self.rounds and n_frames > self.max_num_frames:     # the harness trims after adding, before it infers
                oldest, n = self.rounds.pop(0)
                self._evict_round(oldest)
                n_frames -= n
            images = self.engine.processor.image_processor(images=list(frames), return_tensors="pt")
            ids, tags = self._close_open_round()
            turn = self._encode(self._round_text(time_secs, images["image_grid_thw"]))
            ids += turn; tags += [round_idx] * len(turn)
            self.rounds.append((round_idx, len(frames)))
            if round_idx < self.question_time:                         # before the question: prefill only
                self._forward(ids, tags, images)
                answer = None
            else:
                head = self._encode("<|im_start|>assistant\n")
                answer = self._answer(self._forward(ids + head, tags + [round_idx] * len(head), images), round_idx)
        self._last_answer = answer
        return answer
