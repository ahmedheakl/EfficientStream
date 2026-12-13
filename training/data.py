"""Training records and how a record becomes a training sequence.

A record is one OneStreamer-1M annotation with its video decoded once into frames (prepare_frames.py). Fields used here:
  ref           "<annotation file>:<line>", the record's id
  prompts       the timed text request (prompts[0]); ViSpeak records may hold several text prompts
  timeline      labeled answers ({"type": "response", "at": t, "text": ...}) and standby intervals
  end           the end of the annotated range (s)
  ext_b         seconds of video after the end that are appended as </Silence> seconds (min(30, whole seconds left))
  frames        a .npy of 4 * (end + ext_b) frames
  vispeak       ViSpeak records only: the ViSpeak task (a key of VISPEAK_TASKS)
  own_answers   round records only: the start model's own wrong answers [[t, text], ...] (correct.py)
  onset_rounds  the small models' round only: the seconds whose answer gets --onset_weight (correct.py onset)

Rendering follows the OVO-Timing streaming session of OneStreamer's evaluation harness (VLMEvalKit, qwen3_ovotiming), with
the request as a user turn at its second: the OVO-Timing system prompt; for every second k a user turn with its 4 frames
(4 fps, at most 224 x 224 pixels) and their time tags; from the request's second on, an assistant turn holding that second's
labeled state: </Response> + the answer if an answer is labeled in (k, k + 1], </Standby> inside a labeled standby interval,
</Silence> otherwise. The appended seconds after the end carry no labels, so they are </Silence>. In a round record, each of
the start model's own wrong answers replaces the quiet turn of its second (</Response> + its text, tag OWN + the quiet state).

The prompt, the frame resizing and the chat rendering come from the harness (ONESTREAMER_EVAL/VLMEvalKit on the path).
"""
import math
import os
import random
import sys

import numpy as np

if os.environ.get("ONESTREAMER_EVAL"):
    _HARNESS = os.path.join(os.environ["ONESTREAMER_EVAL"], "VLMEvalKit")
    if _HARNESS not in sys.path:
        sys.path.insert(0, _HARNESS)

FPS = 4
MAX_PIXELS = 224 * 224
RESP, STBY, SIL = "</Response>", "</Standby>", "</Silence>"
OWN = "own:"        # tag of a turn holding the model's own wrong answer: OWN + the quiet state its decision token learns

# ViSpeak's online task prompts (ViSpeak-Bench): the request at second 0 of a ViSpeak record.
VISPEAK_TASKS = {
    "Humor_Reaction": "Continuously watch for a clearly humorous visual event. Once the event is clear enough to understand, react "
                      "naturally and briefly explain what makes it funny.",
    "Gesture_Understanding": "Continue observing the person in the video for a meaningful gesture. Once the gesture is clear, identify "
                             "it and respond naturally according to the preceding conversation.",
    "Visual_Interruption": "Treat the assistant response in the conversation context as ongoing. Continue watching the user for a "
                           "clear body-language signal asking the assistant to stop or be interrupted. Once that signal is clear, stop "
                           "and briefly acknowledge the interruption.",
    "Visual_Wake-Up": "Continuously watch for a greeting or wake-up gesture directed at you. Once the gesture is clear, respond "
                      "naturally with a brief greeting and an offer to help.",
}


def system_prompt():
    from vlmeval.dataset.ovo_timing import _streaming_system_prompt
    return _streaming_system_prompt()


def request_second(rec):
    """The second of a record's first assistant turn: the request's second, 0 for ViSpeak records."""
    return 0 if rec.get("vispeak") else int(float(rec["prompts"][0]["at"]))


def n_rounds(rec, extended=True):
    """Seconds in the sequence: the record, plus its appended seconds unless extended is False."""
    return int(rec["end"]) + (int(rec["ext_b"]) if extended else 0)


def answer_seconds(rec):
    """The seconds of the labeled answers (an answer labeled at t belongs to second ceil(t) - 1), sorted."""
    return sorted(math.ceil(float(e["at"])) - 1 for e in rec["timeline"] if e.get("type") == "response" and e.get("at") is not None)


def read_frames(path, n, offset=0.0, factor=32):
    """uint8 [4 * n, H, W, 3]: the frames at record time t = step / 4 (video time t + offset), each resized as the harness
    does (at most MAX_PIXELS, sides multiples of factor). Raises if the video cannot give every frame."""
    import cv2
    from PIL import Image
    from vlmeval.vlm.qwen3_ovotiming.utils import smart_video_resize
    cap = cv2.VideoCapture(str(path))
    src_fps, count = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    try:
        for step in range(FPS * n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(int((step / FPS + offset) * src_fps), count - 1))
            ok, f = cap.read()
            if not ok:
                raise RuntimeError(f"frame {step} of {FPS * n} unreadable: {path}")
            im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            h, w = smart_video_resize(num_frames=1, height=im.height, width=im.width, factor=factor, frame_min_pixels=factor ** 2,
                                      frame_max_pixels=MAX_PIXELS, force_resize=True)
            out.append(np.asarray(im.resize((w, h))))
    finally:
        cap.release()
    return np.stack(out)


def _standby(k, rec):
    for e in rec["timeline"]:
        if e.get("type") == "standby" and isinstance(e.get("interval"), list) and None not in e["interval"] \
                and float(e["interval"][0]) <= k < float(e["interval"][1]):
            return True
    return False


def gold(k, rec):
    """The labeled state of second k, i.e. of (k, k + 1]."""
    for e in rec["timeline"]:
        if e.get("type") == "response" and e.get("at") is not None and k < float(e["at"]) <= k + 1:
            return RESP + (e.get("text") or "")
    return STBY if _standby(k, rec) else SIL


def _frame_turn(k):
    return "\n".join(f"<{k + j / FPS:.3f}s-{k + (j + 1) / FPS:.3f}s>\n<image>" for j in range(FPS))


def _own(rec, use):
    """Second -> the start model's own wrong answer there (an answer at t belongs to second ceil(t) - 1)."""
    return {math.ceil(float(t)) - 1: text for t, text in rec.get("own_answers") or []} if use else {}


def _messages_request(rec, n, system, own):
    """One timed text request: no assistant turn before the request's second."""
    q, qt = rec["prompts"][0]["text"], int(float(rec["prompts"][0]["at"]))
    wrong = _own(rec, own)
    msgs, tags, last = [{"role": "system", "content": system}], [], None
    for k in range(n):
        if last is not None:
            msgs.append({"role": "assistant", "content": last})
        if k == qt:
            msgs.append({"role": "user", "content": q})
        msgs.append({"role": "user", "content": _frame_turn(k)})
        if k < qt:
            last = None
            continue
        if k in wrong:
            last = RESP + wrong[k]
            tags.append(OWN + gold(k, rec))
        else:
            last = gold(k, rec)
            tags.append(last.split(">")[0] + ">")
    if last is not None:
        msgs.append({"role": "assistant", "content": last})
    return msgs, tags


def _messages_vispeak(rec, n, system, own):
    """A ViSpeak record: the task's instruction is the request at second 0, so every second has an assistant turn; every text
    prompt is a user turn at its second, before that second's frames. A response at t is in second ceil(t) - 1, but never
    before the second of the prompt it answers; a response whose second is taken moves to the next free second."""
    prompts = sorted((int(float(p["at"])), p.get("id"), p["text"]) for p in rec.get("prompts") or []
                     if p.get("kind", "text") == "text" and p.get("at") is not None)
    second_of = {i: t for t, i, _ in prompts}
    resp = {}
    for e in sorted((e for e in rec["timeline"] if e.get("type") == "response" and e.get("at") is not None), key=lambda e: float(e["at"])):
        k = max(math.ceil(float(e["at"])) - 1, second_of.get(e.get("prompt_id"), 0))
        while k in resp and k + 1 < n:
            k += 1
        resp.setdefault(k, RESP + (e.get("text") or ""))
    wrong = _own(rec, own)
    msgs, tags, last = [{"role": "system", "content": system}], [], None
    for k in range(n):
        if last is not None:
            msgs.append({"role": "assistant", "content": last})
        if k == 0:
            msgs.append({"role": "user", "content": VISPEAK_TASKS[rec["vispeak"]]})
        msgs += [{"role": "user", "content": text} for t, _, text in prompts if t == k]
        msgs.append({"role": "user", "content": _frame_turn(k)})
        state = resp.get(k) or (STBY if _standby(k, rec) else SIL)
        last = RESP + wrong[k] if k in wrong else state
        tags.append(OWN + state.split(">")[0] + ">" if k in wrong else last.split(">")[0] + ">")
    msgs.append({"role": "assistant", "content": last})
    return msgs, tags


def messages(rec, n, system, own=False):
    """(chat messages for seconds 0 .. n - 1, one tag per assistant turn: RESP, STBY, SIL or OWN + the quiet state).
    own: the record's own_answers replace the quiet turns of their seconds (round records)."""
    if rec.get("vispeak"):
        return _messages_vispeak(rec, n, system, own)
    return _messages_request(rec, n, system, own)


def pstl(ref, tags):
    """OneStreamer's state-turn subsampling (PSTL): the turns whose state is learned. Turns are grouped by the transition
    (previous tag, tag); the quota is the largest group of transitions into </Response>; a group larger than the quota keeps
    a uniform draw of quota turns (random.Random(ref))."""
    groups = {}
    for j, y in enumerate(tags):
        groups.setdefault((tags[j - 1] if j else None, y), []).append(j)
    quota = max([len(v) for (x, y), v in groups.items() if y == RESP] or [0])
    rng, keep = random.Random(ref), set()
    for key in sorted(groups, key=str):
        v = groups[key]
        keep.update(v if len(v) <= quota else rng.sample(v, quota))
    return keep


def n_record_turns(rec, system):
    """Assistant turns of the record without its appended seconds."""
    return len(messages(rec, n_rounds(rec, extended=False), system)[1])


def stage1_states(ref, tags, n_record):
    """Stage 1's learned state turns: on the record's own turns (the first n_record), PSTL over those turns alone; on the
    appended seconds, PSTL's draw over the whole extended sequence."""
    if not n_record or n_record >= len(tags):
        return pstl(ref, tags)
    keep = {j for j in pstl(ref, tags[:n_record]) if j < n_record}
    return keep | {j for j in pstl(ref, tags) if j >= n_record}


def encode(processor, msgs, frames):
    """input_ids, attention_mask, pixel_values, image_grid_thw (and Qwen3.5's mm_token_type_ids) exactly as the harness's
    engine builds a prompt (_to_chat_messages + apply_chat_template), without the generation prompt."""
    from PIL import Image
    from vlmeval.vlm.qwen3_ovotiming.utils import _Qwen3VLInferenceFastEngine
    images = [Image.fromarray(f) for f in frames]
    chat = _Qwen3VLInferenceFastEngine._to_chat_messages(msgs, images)
    return processor.apply_chat_template(chat, add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt")


def labels(tok, ids, tags, learned_states):
    """Labels (-100 = not learned) and, per assistant turn, (start, end, tag): start is the turn's first content token (its
    decision token), end one past its <|im_end|>. Learned: every </Response> turn (content and <|im_end|>), the state turns in
    learned_states, and on an OWN turn only its decision token, labeled with the quiet state (its own text is not learned)."""
    head = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_id, resp_id = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids(RESP)
    ids = list(ids)
    starts = [j + len(head) for j in range(len(ids) - len(head) + 1) if ids[j:j + len(head)] == head]
    assert len(starts) == len(tags), (len(starts), len(tags))
    lab, turns = [-100] * len(ids), []
    for j, (s, tag) in enumerate(zip(starts, tags)):
        e = ids.index(end_id, s) + 1
        if tag.startswith(OWN):
            assert ids[s] == resp_id, (ids[s], resp_id)
            lab[s] = tok.convert_tokens_to_ids(tag[len(OWN):])
        elif tag == RESP or j in learned_states:
            lab[s:e] = ids[s:e]
        turns.append((s, e, tag))
    return lab, turns
