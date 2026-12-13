"""Frame retrieval: one frame a second is kept with its MobileCLIP2-S0 embedding and how sharp it is, and a question
picks the earlier seconds that best match it (select_frames)."""
import json
import os

import numpy as np
import torch

RECENCY = 1.0     # weight of z(time) added to z(similarity): of two equal matches the later second wins
SHARPNESS = 0.3   # weight of z(log(1 + sharpness)): sharp frames are preferred
TOP_P = 0.9       # of the picked seconds, the smallest set (best first) holding this share of softmax(score) is kept


class FrameIndex:
    """MobileCLIP2-S0 (open_clip format) in float32 on the GPU: unit-length embeddings of frames and questions in one
    space."""

    def __init__(self, path):
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{path}")
        cfg = json.load(open(os.path.join(path, "open_clip_config.json")))
        self.device, self.dtype, self.preprocess = "cuda", torch.float32, preprocess
        self.model = model.to(self.device, self.dtype).eval()
        self.tokenizer = open_clip.get_tokenizer(cfg.get("model_name") or "MobileCLIP2-S0")

    def _finish(self, e):
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def embed_images(self, images):
        px = torch.stack([self.preprocess(im) for im in images]).to(self.device, self.dtype)
        return self._finish(self.model.encode_image(px))

    @torch.no_grad()
    def embed_text(self, texts):
        return self._finish(self.model.encode_text(self.tokenizer(texts).to(self.device)))


def sharpness(im):
    """How sharp a frame is: the variance of the Laplacian of the grey frame at 320 px wide (blurry frames score low)."""
    import cv2
    g = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    return float(cv2.Laplacian(cv2.resize(g, (320, max(1, round(h * 320 / w)))), cv2.CV_64F).var())


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def _pick(times, scores, sharp, k, pool, gap):
    """Up to k of the `pool` best-scored frames, rescored z(score) + SHARPNESS * z(log(1 + sharpness)) and taken best
    first while at least `gap` seconds from those already taken. Indices in time order."""
    times, scores, sh = np.asarray(times, float), np.asarray(scores, float), np.log1p(np.asarray(sharp, float))
    top = np.argsort(-scores, kind="stable")[:pool]
    score = _z(scores[top]) + SHARPNESS * _z(sh[top]) if len(top) > 1 else scores[top]
    chosen = []
    for i in np.argsort(-score, kind="stable"):
        if all(abs(times[top[i]] - times[top[j]]) >= gap for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return sorted((int(top[i]) for i in chosen), key=lambda j: times[j])


def select_frames(times, sims, sharp, k):
    """The frames for a question, as indices in time order: each frame scored z(similarity) + RECENCY * z(time); up to k
    of the 4k best, at least 3 s apart (2 s or 1 s when that gives fewer than k); then of those the smallest set, best
    first, whose softmax(score) mass reaches TOP_P."""
    sims = np.asarray(sims, float)
    if len(sims) > 1:
        sims = _z(sims) + RECENCY * _z(np.asarray(times, float))
    for gap in (3.0, 2.0, 1.0):
        idx = _pick(times, sims, sharp, k, pool=4 * k, gap=gap)
        if len(idx) >= min(k, len(times)):
            break
    if len(idx) > 1:
        sc = sims[idx]
        p = np.exp(sc - sc.max()); p /= p.sum()
        order = np.argsort(-p, kind="stable")
        keep = order[:int(np.searchsorted(np.cumsum(p[order]), TOP_P)) + 1]
        idx = sorted((idx[i] for i in keep), key=lambda j: times[j])
    return idx


class FrameMemory:
    """The frames of one video, one a second: (time, embedding, sharpness)."""

    def __init__(self, index):
        self.index, self.frames = index, []

    def add(self, t, im):
        """Keeps the frame of second t (call once a second)."""
        self.frames.append((float(t), self.index.embed_images([im])[0], sharpness(im)))

    def retrieve(self, question, before, k):
        """The times of up to k kept frames before second `before` that best match `question`, oldest first."""
        cand = [f for f in self.frames if f[0] < before - 1e-6]
        if not cand:
            return []
        q = self.index.embed_text([question])[0]
        sims = np.stack([f[1] for f in cand]).astype(np.float32) @ q.astype(np.float32)
        return [cand[i][0] for i in select_frames([f[0] for f in cand], sims, [f[2] for f in cand], k=k)]
