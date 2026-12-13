"""Scores of the proactive benchmarks.

OVO-Timing      F1 at 2 s, computed as the harness's scorer does (vlmeval/dataset/ovo_timing.py): per task, the mean recall
                and the mean precision over its questions give the task's F1; a run's score is the mean of the task F1s,
                rounded to 2 decimals. The reported cell is the mean of the two sampling draws (--seed_offset 0 and 1).
OmniMMI-PA      proactive alerting: a clip is right when its FIRST alert falls inside the annotated window; the share of
                right clips.
ProactiveVQA    the harness's PAUC at omega = 0.5 from its judge (Qwen3-235B-A22B), per domain, then the mean of the four
                domains.
LiveProBench    the official harness's headline AVG (its score.py over the shards' predictions.jsonl).
usage:
  proactive_score.py ovot <run dir seed 0> <run dir seed 1>  (<run dir>/results_*.jsonl, written by ovo_timing.py)
  proactive_score.py omnimmi <run dir>     (<run dir>/*/pa/shards/predictions-*.jsonl, the harness's OmniMMI output)
  proactive_score.py pvqa <judge dir>      (<judge dir>/*/<domain>/metrics.json, written by eval_queue.py --mode judge)"""
import glob
import json
import os
import sys

DOMAINS = ("EGO", "TV", "VAD", "WEB")


def ovot_f1(run):
    """One OVO-Timing run: the mean over tasks of the F1 at 2 s, in percent."""
    rows = {}
    for f in glob.glob(f"{run}/results_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            rows[r["index"]] = r
    per_task = {}
    for i in sorted(rows):
        r = rows[i]
        p = json.loads(r["prediction"])
        gt = [float(x) for x in p["gt_timestamp"]]
        det = [float(x["time"]) for x in p.get("checked_detections") or []]
        unmatched, hits = list(det), 0
        for g in gt:                     # each ground-truth time takes the first unmatched detection within 2 s
            for j, t in enumerate(unmatched):
                if abs(t - g) <= 2.0:
                    hits += 1; unmatched.pop(j); break
        per_task.setdefault(r["task"], []).append((hits / len(gt) if gt else 0.0, hits / len(det) if det else 0.0))
    f1 = []
    for _, v in sorted(per_task.items()):
        recall, precision = sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
        f1.append(100 * (2 * recall * precision / (recall + precision) if recall + precision else 0.0))
    return sum(f1) / len(per_task)


def ovot(runs):
    f1 = [round(ovot_f1(r), 2) for r in runs]
    return dict(score=sum(f1) / len(f1), draws=f1)


def omnimmi(run):
    hits = {}
    for f in sorted(glob.glob(f"{run}/*/pa/shards/predictions-*.jsonl")):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            lo, hi = (float(v) for v in (r["answer"] if isinstance(r["answer"], list) else json.loads(r["answer"])))
            ts = sorted(float(t) for t in r["response_times_seconds"])
            hits[(os.path.basename(r["video"]), r["question"].strip())] = bool(ts) and lo <= ts[0] <= hi
    return dict(score=100 * sum(hits.values()) / len(hits), n=len(hits))


def pvqa(judge_dir):
    per = {}
    for d in DOMAINS:
        m = glob.glob(f"{judge_dir}/**/{d}/metrics.json", recursive=True)
        if m:
            per[d] = json.load(open(sorted(m)[-1]))["omega=0.5"]
    return dict(score=sum(per.values()) / len(per) if len(per) == 4 else None, domains=per)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    r = dict(omnimmi=lambda: omnimmi(args[0]), pvqa=lambda: pvqa(args[0]), ovot=lambda: ovot(args)).get(cmd, lambda: sys.exit(__doc__))()
    print(json.dumps(r, indent=1))
