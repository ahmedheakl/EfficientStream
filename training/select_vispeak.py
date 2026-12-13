"""Draw the ViSpeak records from OneStreamer-1M's ViSpeak collections (ViSpeak-Instruct and FunQA videos).

Each annotation file teaches one ViSpeak task (Gesture_Understanding_trainv3 -> Gesture_Understanding, HumorQA ->
Humor_Reaction, interruption_text -> Visual_Interruption, wake_up_text -> Visual_Wake-Up). A record is kept when its video
resolves (fetch_media.Resolver), its range is [0, end] with every response inside it, its text is English (at least 90% of
its letters ASCII), and data.py places every response in a second of its own. Per task (in sorted order, one generator,
--seed), the records sorted by ref and shuffled, the first 200 / 150 / 125 / 125 drawn (Gesture / Humor / Interruption /
Wake-Up). Round 1 uses --seed 0; the 4B's round-2 pool uses --seed 1 with --exclude <the seed-0 draw>.
usage: python training/select_vispeak.py --annotations <OneStreamer-1M dir> --media <media dir> --out <jsonl>
       [--seed 0] [--exclude <jsonl>]
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from fetch_media import Resolver  # noqa: E402

FILES = {"Gesture_Understanding_trainv3": "Gesture_Understanding", "HumorQA": "Humor_Reaction",
         "interruption_text": "Visual_Interruption", "wake_up_text": "Visual_Wake-Up"}
DRAW = {"Gesture_Understanding": 200, "Humor_Reaction": 150, "Visual_Interruption": 125, "Visual_Wake-Up": 125}


def english(s):
    letters = [c for c in s if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) >= 0.9 * len(letters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="", help="records drawn before (jsonl), left out")
    args = ap.parse_args()
    exclude = {json.loads(line)["ref"] for line in open(args.exclude)} if args.exclude else set()
    resolver = Resolver(args.media)
    pool = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.annotations, "Proactive_*", "ViSpeak", "*", "*.jsonl"))):
        rel = os.path.relpath(f, args.annotations)
        task = next((t for p, t in FILES.items() if os.path.basename(f).startswith(p)), None)
        if task is None:
            continue
        task_key = os.path.dirname(rel)
        _, coll, ttype = task_key.split("/")
        for i, line in enumerate(open(f)):
            r = dict(json.loads(line), ref=f"{rel}:{i}")
            if r["ref"] in exclude:
                continue
            vr = r.get("video_ranges") or []
            if len(vr) != 1 or float(vr[0][0]) != 0.0:
                continue
            end = float(vr[0][1])
            resp = [e for e in r["timeline"] if e.get("type") == "response" and e.get("at") is not None]
            if not resp or max(float(e["at"]) for e in resp) > end + 1e-6:
                continue
            if not english(" ".join([p.get("text") or "" for p in r.get("prompts") or []] + [e.get("text") or "" for e in resp])):
                continue
            if D.messages(dict(r, vispeak=task, end=end), int(end), "")[1].count(D.RESP) != len(resp):
                continue                                    # a response with no free second
            v = resolver.resolve(r)
            if v is None:
                continue
            pool[task].append(dict(ref=r["ref"], id=r.get("id"), task_key=task_key, ttype=ttype, coll=coll, split="train",
                                   media=v["path"], offset=v["offset"], video=v, end=end, prompts=r.get("prompts") or [],
                                   timeline=r["timeline"], vispeak=task))
    rng, out = random.Random(args.seed), []
    for task in sorted(DRAW):
        xs = sorted(pool[task], key=lambda x: x["ref"])
        rng.shuffle(xs)
        out += xs[:DRAW[task]]
        print(f"select_vispeak: {task} {min(DRAW[task], len(xs))} of {len(xs)}")
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    print(f"select_vispeak: {len(out)} records -> {args.out}")


if __name__ == "__main__":
    main()
