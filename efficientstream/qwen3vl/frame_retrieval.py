"""Retrieval of earlier frames at the question, in the answer stage of the OneStreamer harness.

The harness answers from the caption memory and the 16 most recent frames (1 fps, source pixels). This module puts up
to 32 earlier frames of the clip in front of them, chosen for the question:
  store   one frame per second from the start of the clip up to the first recent frame, at most 128 frames (when full,
          the frame whose neighbours are closest in time is dropped, never the first or the newest); each frame is
          embedded with MobileCLIP2-S0 (float32) and gets a sharpness score. Here the store is filled at the question;
          a live stream fills it as the frames arrive, which gives the same store;
  choice  every stored frame scores z(similarity to the question) + z(time), so later frames count more; frames are
          then picked greedily by z(that score) + 0.3 z(log sharpness), at least 3 s apart (2 s or 1 s when 3 s cannot
          give 32 frames), up to 32; of the picked frames the smallest set holding 0.9 of the softmax of their scores
          is kept (top-p 0.9);
  shown   in time order, resized to a long side of 384 pixels, before the recent frames.

install() patches the harness (onestreamer.cache, onestreamer.video, onestreamer.local_runner); call it before the
harness's answer code is imported. ES_ENCODER is the MobileCLIP2-S0 directory (configs/paths.sh).
"""
import os

import numpy as np
import torch

K = 32            # frames picked per question, before top-p
STORE = 128       # frames kept in the store; also the number of best matches the pick starts from
TOP_P = 0.9
SIDE = 384        # long side of a retrieved frame, in pixels

_sample = None    # the sample whose caption memory was loaded last: the question being answered
_index = None     # the frame encoder, loaded at the first retrieval


class FrameIndex:
    """MobileCLIP2-S0 (open_clip format) in float32: unit-length embeddings of frames and questions."""

    def __init__(self, path, device="cuda"):
        import json
        import open_clip
        self.device = device
        model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{path}")
        name = json.load(open(os.path.join(path, "open_clip_config.json"))).get("model_name") or "MobileCLIP2-S0"
        self.preprocess = preprocess      # MobileCLIP2-S0's own (resize 256, centre crop 256, mean 0 / std 1), from its config
        self.model = model.to(device, torch.float32).eval()
        self.tokenizer = open_clip.get_tokenizer(name)

    @staticmethod
    def _unit(e):
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def embed_images(self, images):
        px = torch.stack([self.preprocess(im) for im in images]).to(self.device, torch.float32)
        return self._unit(self.model.encode_image(px))

    @torch.no_grad()
    def embed_text(self, texts):
        return self._unit(self.model.encode_text(self.tokenizer(texts).to(self.device)))


def sharpness(im):
    """Variance of the Laplacian at 320 pixels wide; blurry frames score low."""
    import cv2
    g = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    return float(cv2.Laplacian(cv2.resize(g, (320, max(1, round(h * 320 / w)))), cv2.CV_64F).var())


def resize_long(im, side):
    """Shrink so the long side is at most `side`, keeping the aspect ratio; sides are multiples of 32."""
    from PIL import Image
    w, h = im.size
    k = min(1.0, side / max(w, h))
    return im.convert("RGB").resize((max(32, round(w * k / 32) * 32), max(32, round(h * k / 32) * 32)), Image.BICUBIC)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def _pick(times, scores, sharp, gap):
    """Up to K frames: among the STORE best by score, greedily by z(score) + 0.3 z(log sharpness), at least `gap`
    seconds apart. Indices in time order."""
    times, scores, sh = np.asarray(times, float), np.asarray(scores, float), np.log1p(np.asarray(sharp, float))
    top = np.argsort(-scores, kind="stable")[:STORE]
    rank = _z(scores[top]) + 0.3 * _z(sh[top]) if len(top) > 1 else scores[top]
    chosen = []
    for i in np.argsort(-rank, kind="stable"):
        if all(abs(times[top[i]] - times[top[j]]) >= gap for j in chosen):
            chosen.append(i)
        if len(chosen) == K:
            break
    return sorted((int(top[i]) for i in chosen), key=lambda j: times[j])


def select_frames(times, sims, sharp):
    """The frames for a question (indices in time order), from their times, similarities and sharpness."""
    scores = np.asarray(sims, float)
    if len(scores) > 1:                                    # later frames count more: z(similarity) + z(time)
        scores = _z(scores) + _z(np.asarray(times, float))
    for gap in (3.0, 2.0, 1.0):
        idx = _pick(times, scores, sharp, gap)
        if len(idx) >= min(K, len(times)):
            break
    if len(idx) > 1:                                       # top-p over the softmax of the picked frames' scores
        sc = scores[idx]
        pr = np.exp(sc - sc.max()); pr /= pr.sum()
        order = np.argsort(-pr, kind="stable")
        keep = order[:int(np.searchsorted(np.cumsum(pr[order]), TOP_P)) + 1]
        idx = sorted((idx[i] for i in keep), key=lambda j: times[j])
    return idx


class FrameStore:
    """Earlier frames, at most STORE of them, spread over the clip: when full, the frame whose neighbours are closest
    in time is dropped (never the first or the newest)."""

    def __init__(self, index):
        self.index, self.frames = index, []                # (time, image, embedding, sharpness)

    def add(self, t, im):
        self.frames.append((float(t), im, self.index.embed_images([im])[0], sharpness(im)))
        if len(self.frames) > STORE:
            ts = [f[0] for f in self.frames]
            self.frames.pop(1 + int(np.argmin([ts[j + 1] - ts[j - 1] for j in range(1, len(self.frames) - 1)])))

    def retrieve(self, question):
        """The frames for the question, in time order, resized to a long side of SIDE pixels."""
        if not self.frames:
            return []
        q = self.index.embed_text([question])[0]
        sims = np.stack([f[2] for f in self.frames]).astype(np.float32) @ q.astype(np.float32)
        idx = select_frames([f[0] for f in self.frames], sims, [f[3] for f in self.frames])
        return [(self.frames[i][0], resize_long(self.frames[i][1], SIDE)) for i in idx]


def _retrieve(read, video, start, recent):
    """The earlier frames for the current question: the clip from `start` up to the first recent frame, at 1 fps."""
    global _index
    first = float(recent[0][0])
    n = int(first - float(start))
    if n < 1:
        return []
    past = read(video, start, first, recent_frames=n + 1, sample_fps=1.0)
    if _index is None:
        _index = FrameIndex(os.environ["ES_ENCODER"])
    store = FrameStore(_index)
    for t, im in past:
        if t < first - 1e-6:
            store.add(t, im)
    return store.retrieve(_sample.question)


def install():
    import common  # noqa: F401  (the harness's run_script/common.py: puts its source directories on sys.path)
    import onestreamer.cache as C, onestreamer.video as V, onestreamer.local_runner as LR
    read = V.read_recent_frames

    def note_sample(load):                                 # the caption loaders are called with the sample
        def wrapped(*args, **kwargs):
            global _sample
            data, cached, path = load(*args, **kwargs)
            _sample = kwargs.get("sample")
            return data, cached, path
        return wrapped

    def recent_frames(video, start, end, recent_frames=16, sample_fps=1.0):
        frames = read(video, start, end, recent_frames=recent_frames, sample_fps=sample_fps)
        if recent_frames == 16 and _sample is not None:    # the answer stage's 16 recent frames
            frames = list(_retrieve(read, video, start, frames)) + list(frames)
        return frames

    for module in (C, LR):
        for name in ("load_or_create_caption", "load_or_create_shared_caption"):
            if hasattr(module, name):
                setattr(module, name, note_sample(getattr(module, name)))
    V.read_recent_frames = recent_frames
    LR.read_recent_frames = recent_frames
