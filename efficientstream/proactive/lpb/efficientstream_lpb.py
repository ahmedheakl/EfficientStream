"""EfficientStream as a LiveProBench model (the official harness, github.com/v0yager33/LiveProBench at 116f228).

For every poll the harness builds one conversation (proactive_bench.conversation.build_request): the system prompt, the
row's query, the row's acknowledgement as an assistant turn, the spoken turns of seconds that fell out of the 30-second
window, then a (chunk turn, assistant turn) pair for every earlier second in the window, and last the polled second's chunk
turn. This adapter rewrites that conversation, turn for turn, in the layout the model was trained with (OVO-Timing's
streaming layout):
  system     the OVO-Timing streaming system prompt (vlmeval.dataset.ovo_timing._streaming_system_prompt)
  user       the query text as published (its request at second 0, before the first frames)
  assistant  </Response> + the acknowledgement
  assistant  </Response> + text, for every spoken turn carried from before the window
  per second user       "<t+0.500s-t+1.000s>\\n<image>\\n<t+1.000s-t+1.500s>\\n<image>": frame_00 (the middle of the
                        second) and frame_01 (its last frame), tagged with their stream-clock times as a 2 fps stream is
                        tagged (a frame at time x is <x-x+0.5>)
             assistant  </Response> + text where the harness gives speech, else </Silence>
  the polled second's user turn, then the generation prompt (<|im_start|>assistant\\n).
Rendering is the harness engine's own: _Qwen3VLInferenceFastEngine._to_chat_messages and the processor's chat template.
Frames: each published frame is resized as the harness's OVO-Timing driver does (smart_video_resize, factor 32, at most
224 * 224 pixels, force_resize), then goes through the checkpoint's processor with its defaults; LiveProBench's cap of
602112 pixels per image is checked on every poll. Decoding: greedy, at most --max-tokens new tokens, stopped by the
checkpoint's end tokens, special tokens kept, end tokens stripped as the harness does. A reply is speech iff it starts with
</Response>; </Standby> and </Silence> are silence. Every poll is a full prefill of its prompt."""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from proactive_bench.conversation import Request, turn_text
from proactive_bench.media import IMAGE, Capabilities, MediaRef
from proactive_bench.models.base import Dialect, GenerationConfig, ModelError
from proactive_bench.models.local import LocalModel

RESP, STBY, SIL = "</Response>", "</Standby>", "</Silence>"
# The chunk turn as the harness composes it for this dialect. Never shown to the model: the adapter reads the second's
# stream-clock start out of it and writes the model's own frame turn.
CHUNK_HEAD = "@lpb_chunk start={start} end={end}\n"
CHUNK_RE = re.compile(r"@lpb_chunk start=(\d+(?:\.\d+)?) end=(\d+(?:\.\d+)?)\n")
FRAMES_PER_CHUNK = 2
FRAME_TAGS = ((0.5, 1.0), (1.0, 1.5))   # (lo, hi) of frame_00 and frame_01, in seconds after the chunk's stream start
MAX_PIX = 224 * 224                     # the OVO-Timing driver's frame budget (Qwen3OVOTiming encode_frame_size)
LPB_PIXEL_CAP = 602112                  # LiveProBench's per-image budget (models/base.py LONGEST_EDGE)


def ovo_system_prompt() -> str:
    from vlmeval.dataset.ovo_timing import _streaming_system_prompt
    return _streaming_system_prompt()


@dataclass(frozen=True)
class StreamDialect(Dialect):
    """The model's three states. Speech iff the reply starts with </Response>; a spoken turn is </Response> + text (no
    space, as in the training data); a silent turn is </Silence>."""

    def spoke(self, text: Optional[str]) -> bool:
        return text is not None and str(text).strip().startswith(RESP)

    def as_speech(self, text: str) -> str:
        body = str(text or "").strip()
        return body if body.startswith(RESP) else RESP + body


def make_dialect() -> StreamDialect:
    return StreamDialect(silence=SIL, speak_prefix=RESP, hidden=(STBY,), system_prompt=ovo_system_prompt(),
                         chunk_turn=CHUNK_HEAD + "{media}", query_turn="{text}", native=True)


class EfficientStreamLPB(LocalModel):
    """An EfficientStream checkpoint loaded in this process (the harness's Qwen3VLChat and engine); one row at a time."""

    default_name = "efficientstream"
    has_audio_encoder = False
    required_frames_per_chunk = FRAMES_PER_CHUNK

    def __init__(self, checkpoint: str, generation: Optional[GenerationConfig] = None, display_name: str = "",
                 device: str = "cuda") -> None:
        super().__init__(checkpoint=checkpoint, capabilities=Capabilities(video=False, image=True, audio=False),
                         generation=generation, display_name=display_name, device=device)
        if float(self.generation.temperature) != 0.0:
            raise ValueError("this adapter decodes greedily only (--temperature 0)")
        self.dialect = make_dialect()
        self._row: Optional[str] = None
        self._images: Dict[str, Any] = {}       # the current row's resized frames, by path
        self._lock = threading.Lock()

    def _load(self) -> None:
        from vlmeval.vlm.qwen3_vl.model import Qwen3VLChat
        from vlmeval.vlm.qwen3_ovotiming.utils import _Qwen3VLInferenceFastEngine, processor_visual_geometry
        vlm = Qwen3VLChat(model_path=self.checkpoint, max_new_tokens=self.generation.max_tokens, temperature=0.0,
                          do_sample=False)
        self.engine = _Qwen3VLInferenceFastEngine(vlm)
        self.processor, self.model = self.engine.processor, self.engine.model
        self.tokenizer = self.processor.tokenizer
        self.factor = processor_visual_geometry(self.processor)[2]
        self.patch = int(self.processor.image_processor.patch_size)

    def close(self) -> None:
        self.engine = None
        super().close()

    def generate(self, request: Request) -> str:
        with self._lock:
            self.ensure_loaded()
            if request.sample_id != self._row:         # rows run one at a time: keep only this row's frames
                self._row = request.sample_id
                self._images = {}
            try:
                msgs, paths = self._fold(request)
                return self._reply(msgs, paths, request.sample_id)
            except ModelError:
                raise
            except Exception as exc:                   # noqa: BLE001 - one row must not end the run
                raise ModelError(f"{self.name}: {type(exc).__name__}: {exc}") from exc

    def _fold(self, request: Request) -> Tuple[List[Dict[str, Any]], List[str]]:
        """The harness's conversation in the model's layout: (messages, frame paths in order)."""
        turns = request.turns
        if len(turns) < 4 or [t.role for t in turns[:3]] != ["system", "user", "assistant"] or turns[-1].role != "user":
            raise ModelError(f"{self.name}: unexpected conversation shape {[t.role for t in turns[:4]]}...{turns[-1].role}")
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": turn_text(turns[0])},
                                      {"role": "user", "content": turn_text(turns[1])}]
        paths: List[str] = []
        seen_chunk = False
        for i, turn in enumerate(turns[2:], start=2):
            if turn.role == "assistant":
                text = turn_text(turn).strip()
                if self.dialect.spoke(text):
                    msgs.append({"role": "assistant", "content": text})
                elif not seen_chunk:
                    raise ModelError(f"{request.sample_id}: a silent assistant turn before any chunk")
                else:
                    msgs.append({"role": "assistant", "content": SIL})
                continue
            if turn.role != "user" or isinstance(turn.content, str) or not turn.content:
                raise ModelError(f"{request.sample_id}: turn {i} is not a chunk turn")
            head, refs = turn.content[0], list(turn.content[1:])
            m = CHUNK_RE.fullmatch(head) if isinstance(head, str) else None
            frames_ok = len(refs) == FRAMES_PER_CHUNK and all(isinstance(r, MediaRef) and r.kind == IMAGE for r in refs)
            if m is None or not frames_ok:
                raise ModelError(f"{request.sample_id}: turn {i} is not '<head><frame_00><frame_01>'")
            start = float(m.group(1))
            seen_chunk = True
            tags = [(start + lo, start + hi) for lo, hi in FRAME_TAGS]
            msgs.append({"role": "user", "content": "\n".join(f"<{lo:.3f}s-{hi:.3f}s>\n<image>" for lo, hi in tags)})
            paths += [r.path for r in refs]
        return msgs, paths

    def _image(self, path: str):
        im = self._images.get(path)
        if im is None:
            from PIL import Image
            from vlmeval.vlm.qwen3_ovotiming.utils import smart_video_resize
            with Image.open(path) as src:
                frame = src.convert("RGB")
            w, h = frame.size
            hb, wb = smart_video_resize(num_frames=1, height=h, width=w, factor=self.factor,
                                        frame_min_pixels=self.factor ** 2, frame_max_pixels=MAX_PIX, force_resize=True)
            im = self._images[path] = frame.resize((wb, hb))
        return im

    def _reply(self, msgs, paths, sid: str) -> str:
        import torch
        images = [self._image(p) for p in paths]
        chat = self.engine._to_chat_messages(msgs, images)
        inputs = self.processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                    return_tensors="pt").to(self.engine.device)
        grid = inputs.get("image_grid_thw")
        px = [int(h) * int(w) * self.patch ** 2 for _, h, w in grid.tolist()] if grid is not None else []
        if len(px) != len(paths):
            raise ModelError(f"{sid}: {len(px)} image grids for {len(paths)} frames")
        if px and max(px) > LPB_PIXEL_CAP:
            raise ModelError(f"{sid}: an image of {max(px)} pixels is over LiveProBench's cap of {LPB_PIXEL_CAP}")
        tok = self.tokenizer
        gen = dict(max_new_tokens=self.generation.max_tokens, do_sample=False, use_cache=True,
                   pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen.update(self.engine.generation_options)       # as the harness engine's infer() at temperature 0
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen, return_dict_in_generate=True)
        new = out.sequences[0, int(inputs["input_ids"].shape[-1]):]
        return self.engine._strip_end_tokens(self.processor.batch_decode(new[None], skip_special_tokens=False)[0])

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update(frames_per_chunk=FRAMES_PER_CHUNK, frame_tags=[list(t) for t in FRAME_TAGS],
                    frame_resize=f"smart_video_resize(factor 32, max {MAX_PIX} px, force_resize), then the processor's defaults",
                    system_prompt_sha256=hashlib.sha256(self.dialect.system_prompt.encode()).hexdigest(),
                    decoding="greedy")
        return info
