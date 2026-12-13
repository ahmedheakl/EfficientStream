"""Turn selected records into training records: check each video by decoding, decode its frames once, count its tokens.

For every selected record (select_stage1.py, select_vispeak.py): the video's length by OpenCV (frame count / fps); a record
needs at least --margin seconds of video after its end (10 for Stage-1 records, 0 for ViSpeak clips, which end at their last
reply); ext_b = min(30, whole seconds left) seconds are appended after the end. The frames of all end + ext_b seconds
(data.read_frames: 4 per second, at most 224 x 224) go to <data>/frames/<key>.npy; the sequence is rendered with --model's
processor (the 4B base's, for every model size) to count its tokens: prefix_tokens without the appended seconds (used
to spread a step's records over the GPUs) and tokens with them. A record over 131,072 tokens, or whose video fails, is
listed in <out dir>/exclude.txt and left out. A record that already carries ext_b and prefix_tokens (the shipped data/train
files, as the released runs used them) keeps them; its video must cover the end + ext_b seconds.
Writes <out dir>/train.jsonl and <out dir>/held.jsonl (the selection's splits, in the selection's order) and exclude.txt.
usage: python training/prepare_frames.py <selected jsonl> --data <dir> --out_dir <dir> --model <4B base dir>
       [--margin 10] [--workers 48]
"""
import argparse
import hashlib
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("selected")
ap.add_argument("--data", required=True, help="the frames go to <data>/frames")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--margin", type=float, default=10.0)
ap.add_argument("--max_tokens", type=int, default=131072)
ap.add_argument("--workers", type=int, default=48)
args = ap.parse_args()


def init():
    global proc, system, D
    import cv2
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    import data as D_
    from transformers import AutoProcessor
    D = D_
    proc, system = AutoProcessor.from_pretrained(args.model), D_.system_prompt()


def work(r):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(r["media"])
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not n or not fps:
        return dict(r, error="video missing or unreadable")
    left = n / fps - r["offset"] - r["end"]
    if "ext_b" in r:                                                    # shipped: kept
        if left < r["ext_b"]:
            return dict(r, error=f"video left {left:.2f} s < ext_b {r['ext_b']} s")
    elif left < args.margin:
        return dict(r, error=f"video left {left:.2f} s < {args.margin} s")
    rec = r if "ext_b" in r else dict(r, ext_b=int(min(30, math.floor(left))))
    if r["split"] != "train":
        return rec
    path = os.path.join(args.data, "frames", hashlib.sha1(r["ref"].encode()).hexdigest()[:20] + ".npy")
    frames = np.load(path, mmap_mode="r") if os.path.exists(path) else None
    if frames is None or len(frames) != 4 * D.n_rounds(rec):           # decoded once; a rerun reuses the frames
        try:
            frames = D.read_frames(r["media"], D.n_rounds(rec), r["offset"])
        except Exception as e:
            return dict(r, error=str(e)[:200])
        np.save(path + ".tmp.npy", frames)
        os.replace(path + ".tmp.npy", path)
    frames = np.asarray(frames)
    count = {}
    for extended in (False, True):
        nr = D.n_rounds(rec, extended)
        count[extended] = len(D.encode(proc, D.messages(rec, nr, system)[0], frames[:4 * nr])["input_ids"][0])
    if count[True] > args.max_tokens:
        os.remove(path)
        return dict(r, error=f"{count[True]} tokens > {args.max_tokens}")
    return dict(rec, frames=path, prefix_tokens=r.get("prefix_tokens", count[False]), tokens=count[True])


if __name__ == "__main__":
    sel = [json.loads(line) for line in open(args.selected)]
    os.makedirs(os.path.join(args.data, "frames"), exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with Pool(args.workers, initializer=init) as pool:
        rows = []
        for k, row in enumerate(pool.imap(work, sel, chunksize=1), 1):
            rows.append(row)
            if k % 200 == 0 or k == len(sel):
                print(f"prepare: {k}/{len(sel)}, {sum('error' in x for x in rows)} left out", flush=True)
    for split in ("train", "held"):
        with open(os.path.join(args.out_dir, f"{split}.jsonl"), "w") as fo:
            fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows if "error" not in x and x["split"] == split)
    with open(os.path.join(args.out_dir, "exclude.txt"), "w") as fo:
        fo.writelines(x["ref"] + "\n" for x in rows if "error" in x)
    print(f"prepare: {sum('error' not in x for x in rows)} records, {sum('error' in x for x in rows)} left out -> {args.out_dir}")
