"""Stage 0's records: OneStreamer-1M annotations and LLaVA-Video-178K conversations, each with its media file.

data/train/stream_refs.jsonl.gz lists the records of the released runs in their order: 1,039,843 records, of which 969,843
are annotations whose media are in the public packages (training/README.md; ODV-Bench's test media excluded) and 70,000
are LLaVA-Video-178K conversations (35,000 multiple-choice, 35,000 open-ended). A line holds ref (an annotation
"<file>:<line>", or a conversation "LLaVA-Video-178K/<qa file>:<index>" with its id and task_key), media (the path under
the media folder) and, where the media is not a whole video, media_kind ("image", or "frames": a folder of JPEG frames at
media_fps) or media_offset (the record's second 0 in a longer video).

records  Rebuilds the records for stream_train.py: the annotation (or the conversation) + media, ref and task_key.
media    Per package: the records it serves and how many of their media files are missing under --media.

usage: python training/stream_data.py records --refs data/train/stream_refs.jsonl.gz --annotations <OneStreamer-1M dir>
           --media <dir> --out <jsonl>
       python training/stream_data.py media --refs data/train/stream_refs.jsonl.gz --media <dir> [--missing <txt>]
"""
import argparse
import collections
import gzip
import json
import os

LLAVA = "lmms-lab_LLaVA-Video-178K"


def read_refs(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def conversation(d):
    return "task_key" in d


def records(a):
    refs = read_refs(a.refs)
    want = collections.defaultdict(set)                     # annotation file -> line numbers
    qa = collections.defaultdict(set)                       # LLaVA-Video QA file -> indices
    for d in refs:
        f, n = d["ref"].rsplit(":", 1)
        if conversation(d):
            qa[os.path.join(LLAVA, d["media"].split("/")[2], f.split("/", 1)[1])].add(int(n))
        else:
            want[f].add(int(n))
    lines = {}
    for f, ns in want.items():
        with open(os.path.join(a.annotations, f)) as fh:
            for n, line in enumerate(fh):
                if n in ns:
                    lines[(f, n)] = line
    convs = {}
    for f, ns in qa.items():
        rows = json.load(open(os.path.join(a.media, f)))
        for n in ns:
            convs[(os.path.basename(f), n)] = rows[n]
    missing = 0
    with open(a.out, "w") as out:
        for d in refs:
            f, n = d["ref"].rsplit(":", 1)
            media = os.path.join(a.media, d["media"])
            missing += not os.path.exists(media)
            if conversation(d):
                c = convs[(f.split("/", 1)[1], int(n))]
                assert c["id"] == d["id"], (d["ref"], c["id"])
                r = dict(id=c["id"], conversations=c["conversations"], media=media, ref=d["ref"], task_key=d["task_key"])
            else:
                r = json.loads(lines[(f, int(n))])
                r.update({k: d[k] for k in ("media_kind", "media_fps", "media_offset") if k in d})
                r.update(media=media, ref=d["ref"], task_key="/".join(f.split("/")[:3]))
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(refs)} records -> {a.out}; media not found: {missing}")


def media(a):
    total, gone, lost = collections.Counter(), collections.Counter(), []
    for d in read_refs(a.refs):
        pkg = d["media"].split("/")[0]
        total[pkg] += 1
        if not os.path.exists(os.path.join(a.media, d["media"])):
            gone[pkg] += 1
            lost.append(d["media"])
    for pkg, n in total.most_common():
        print(f"{n:8d} records  {gone[pkg]:8d} media missing  {pkg}")
    if a.missing:
        open(a.missing, "w").write("\n".join(sorted(set(lost))) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("records")
    r.add_argument("--refs", required=True)
    r.add_argument("--annotations", required=True)
    r.add_argument("--media", required=True)
    r.add_argument("--out", required=True)
    m = sub.add_parser("media")
    m.add_argument("--refs", required=True)
    m.add_argument("--media", required=True)
    m.add_argument("--missing")
    a = ap.parse_args()
    dict(records=records, media=media)[a.cmd](a)
