"""The Stage-1 records (and the round-2 pool) from the public OneStreamer-1M annotations.

--refs <jsonl> rebuilds a shipped selection: data/train/stage1_refs.jsonl holds the released run's 3,000 training and 200
evaluation records (data/train/vispeak_refs.jsonl its 599 ViSpeak records), each as its annotation's ref, split, and video
(package, file, media offset), with the appended seconds (ext_b) and token count the run used. The records come out in the
file's order (the rollouts seed each record by its line number), each annotation read from the annotations by its ref.

Without --refs, the selection rule draws them anew. Candidates: the proactive records (Proactive_QA, Proactive_Interaction) with exactly one timed text prompt, at least one
labeled answer, every answer after the prompt's second and inside the annotated range, the range starting at 0, and a video
that resolves in the public packages (fetch_media.Resolver). A candidate is eligible when its video runs at least 10 s past the
record's end (duration - media offset >= end + 10) and the sequence with its appended seconds stays within 400 s
(end + min(30, whole seconds left) <= 400, about the 131,072-token cap; prepare_frames.py applies the exact cap).
Strata: task type (the third part of the annotation's folder), then collection. Each stratum's candidates are sorted by ref
and shuffled once, the strata in sorted order with one generator (seed 0). First the evaluation records (--held), one per
video, then the training records (--train) from the same orders, never on an evaluation video. Each set is spread evenly over
the task types and then over the collections of each type, capped by what a stratum can give (water-filling). Durations are
read from the container headers lazily, in each stratum's order, until its quota is met (cached in <out dir>/durations.json).
prepare_frames.py checks every selected video by decoding and lists the records it cannot use; rerun this script with
--exclude <that list> to replace them (the evaluation and training sets are drawn again with those records left out).

Writes <out>: one line per selected record (the annotation, ref, task_key, ttype, coll, split, media, offset, end, video).
usage: python training/select_stage1.py --annotations <OneStreamer-1M dir> --media <media dir> --out <jsonl>
       [--refs <jsonl> | --train 3000 --held 200 [--exclude <file of refs>]]
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_media import Resolver, duration  # noqa: E402

MARGIN, MAX_S = 10.0, 400.0


def candidates(root):
    """(task type, collection) -> candidate dicts, from the annotation files under root."""
    pool = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(root, "Proactive_*", "*", "*", "*.jsonl"))):
        rel = os.path.relpath(f, root)
        task_key = os.path.dirname(rel)
        _, coll, ttype = task_key.split("/")
        for i, line in enumerate(open(f)):
            r = json.loads(line)
            pr = r.get("prompts") or []
            if len(pr) != 1 or pr[0].get("kind") != "text" or pr[0].get("at") is None:
                continue
            resp = [float(e["at"]) for e in r.get("timeline") or [] if e.get("type") == "response" and e.get("at") is not None]
            vr = r.get("video_ranges") or []
            if not resp or len(vr) != 1 or float(vr[0][0]) != 0.0:
                continue
            qt, end = int(float(pr[0]["at"])), float(vr[0][1])
            if min(resp) <= qt or max(resp) > end + 1e-6:
                continue
            pool[(ttype, coll)].append(dict(ref=f"{rel}:{i}", task_key=task_key, ttype=ttype, coll=coll, end=end,
                                            **{k: r.get(k) for k in ("id", "source", "video_name", "video_path")}))
    return pool


def annotations(root, refs):
    """ref -> the annotation line, for the given refs."""
    by_file, out = collections.defaultdict(set), {}
    for ref in refs:
        f, i = ref.rsplit(":", 1)
        by_file[f].add(int(i))
    for f, lines in by_file.items():
        for i, line in enumerate(open(os.path.join(root, f))):
            if i in lines:
                out[f"{f}:{i}"] = json.loads(line)
    return out


def video_keys(c):
    """Ids of a record's video: its file, and its name without package prefixes (v_, ytb_) and clip suffixes."""
    out = {c["media"]}
    for s in (os.path.basename(c["media"]).rsplit(".", 1)[0], (c.get("video_name") or "")):
        s = re.sub(r"^(ytb_|v_)", "", s.rstrip("/"))
        if s:
            out.add(s)
            if re.match(r"^[A-Za-z0-9_-]{11}([._:-].*)?$", s):
                out.add(s[:11])                             # a YouTube id with a clip or segment suffix
    return out


def waterfill(total, avail):
    """Equal shares of total over the keys of avail, capped by availability; the remainder by sorted key order."""
    out, left, keys = {}, total, sorted(avail)
    while keys:
        share = left // len(keys)
        small = [k for k in keys if avail[k] <= share]
        if not small:
            for i, k in enumerate(keys):
                out[k] = share + (1 if i < left - share * len(keys) else 0)
            return out
        for k in small:
            out[k] = avail[k]
            left -= avail[k]
            keys.remove(k)
    return out


def allocate(total, avail):
    """Two levels: task types, then the collections of each task type."""
    by_type = collections.defaultdict(dict)
    for (t, c), n in avail.items():
        by_type[t][c] = n
    out = {}
    for t, q in waterfill(total, {t: sum(v.values()) for t, v in by_type.items()}).items():
        for c, n in waterfill(q, by_type[t]).items():
            out[(t, c)] = n
    return out


def from_refs(args):
    rows = [json.loads(line) for line in open(args.refs)]
    full, resolver, missing = annotations(args.annotations, [r["ref"] for r in rows]), Resolver(args.media), []
    with open(args.out, "w") as fo:
        for r in rows:
            a = full[r["ref"]]
            task_key = os.path.dirname(r["ref"].rsplit(":", 1)[0])
            _, coll, ttype = task_key.split("/")
            v = resolver.locate(r["repo"], r["file"], r["offset"])
            if v is None:
                missing.append(r["ref"])
                continue
            fo.write(json.dumps(dict(a, **r, task_key=task_key, ttype=ttype, coll=coll, end=float(a["video_ranges"][0][1]),
                                     media=v["path"], video=v), ensure_ascii=False) + "\n")
    print(f"select: {len(rows) - len(missing)} of {len(rows)} records from {args.refs} -> {args.out}; video not found: {missing[:3]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--held", type=int, default=200)
    ap.add_argument("--exclude", default=None, help="refs prepare_frames.py could not use")
    ap.add_argument("--refs", default=None, help="a shipped selection (data/train/*_refs.jsonl) instead of the rule")
    args = ap.parse_args()
    if args.refs:
        return from_refs(args)
    bad = {line.strip() for line in open(args.exclude)} if args.exclude else set()
    cache_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "durations.json")
    dur = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    resolver = Resolver(args.media)

    pool = {}
    for k, cs in sorted(candidates(args.annotations).items()):
        keep = []
        for c in cs:
            v = resolver.resolve(c)
            if v is not None:
                keep.append(dict(c, media=v["path"], offset=v["offset"], video=v))
        if keep:
            pool[k] = keep
    rng = random.Random(0)
    for k in sorted(pool):
        pool[k].sort(key=lambda x: x["ref"])
        rng.shuffle(pool[k])
    for cs in pool.values():
        for c in cs:
            c["vkeys"] = video_keys(c)

    def known(c):
        return c["media"] in dur

    def ok(c):
        d = dur.get(c["media"])
        return d is not None and c["ref"] not in bad and d - c["offset"] >= c["end"] + MARGIN \
            and c["end"] + min(30.0, math.floor(d - c["offset"] - c["end"])) <= MAX_S

    def probe(cs):
        todo = {c["media"]: c["video"] for c in cs if not known(c)}
        print(f"select: reading {len(todo)} durations", flush=True)
        for i, (m, v) in enumerate(sorted(todo.items()), 1):
            try:
                dur[m] = duration(v)
            except Exception as e:
                print("unreadable", m, str(e)[:120], flush=True)
                dur[m] = None
            if i % 500 == 0:
                json.dump(dur, open(cache_path, "w"))
        json.dump(dur, open(cache_path, "w"))

    def pick(total, taken_keys, taken_refs, one_per_video):
        """Fill the quotas of total from the strata orders, reading durations as needed; {stratum: [records]}."""
        def excluded(c):
            return c["ref"] in taken_refs or bool(c["vkeys"] & taken_keys)
        cap = {}                                            # strata that ran out: what they can give
        while True:
            avail = {k: cap.get(k, sum(1 for c in cs if not excluded(c) and (not known(c) or ok(c)))) for k, cs in pool.items()}
            quota = allocate(total, avail)
            need, got, seen = [], {}, set()
            for k in sorted(pool):
                sel, n_need, exhausted = [], 0, True
                for c in pool[k]:
                    if len(sel) >= quota[k]:
                        exhausted = False
                        break
                    if excluded(c) or (one_per_video and c["vkeys"] & seen):
                        continue
                    if not known(c):
                        need.append(c)
                        n_need += 1
                        if n_need >= 2 * (quota[k] - len(sel)) + 20:
                            exhausted = False
                            break
                        continue
                    if ok(c):
                        sel.append(c)
                        if one_per_video:
                            seen |= c["vkeys"]
                got[k] = sel
                if exhausted and not n_need and len(sel) < quota[k]:
                    cap[k] = len(sel)
            if need:
                probe(need)
                continue
            if all(len(got[k]) >= quota[k] for k in pool):
                return got

    held = pick(args.held, set(), set(), True)
    held_refs = {c["ref"] for v in held.values() for c in v}
    held_keys = set().union(*[c["vkeys"] for v in held.values() for c in v])
    train = pick(args.train, held_keys, held_refs, False)
    n = collections.Counter()
    full = annotations(args.annotations, [c["ref"] for sel in (held, train) for v in sel.values() for c in v])
    with open(args.out, "w") as fo:
        for split, sel in (("held", held), ("train", train)):
            for k in sorted(sel):
                for c in sel[k]:
                    row = {key: val for key, val in c.items() if key != "vkeys"}
                    fo.write(json.dumps(dict(full[c["ref"]], **row, split=split, dur=dur[c["media"]]), ensure_ascii=False) + "\n")
                    n[split] += 1
    print(f"select: {n['held']} evaluation + {n['train']} training records -> {args.out}")


if __name__ == "__main__":
    main()
