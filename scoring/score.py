"""Scores of the perception and memory benchmarks, from the outputs of scripts/eval_4b.sh and scripts/eval_small.sh.

OVO-Bench       the official score: per group (real-time, backward, forward) the mean of its subtasks' accuracies, then the mean of
                the three groups. Forward questions are scored by substring match of the answer (Yes / No), the others by option letter.
StreamingBench  accuracy over its 2,495 real-time questions (ODV-Bench: accuracy over its questions).
StreamBench     Llama-3-8B judge (scoring/judge_streambench.py), the mean over its six classes of the share judged 'yes'.
TwinPast        branch accuracy and pair accuracy (both branches of a pair right) over all 350 pairs; a missing branch counts as wrong.

usage:
  score.py ovo <run dir> [<run dir> ...]                      4B OVO-Bench (the real-time + backward and the forward runs)
  score.py mcq <run dir>                                      4B StreamingBench or ODV-Bench
  score.py streambench <judged jsonl> [<judged jsonl> ...]    judge outputs (class + llama_pred)
  score.py twinpast <shard jsonl glob>                        4B TwinPast (efficientstream/qwen3vl/twinpast_run.py)
  score.py qwen35 <out prefix>                                2B / 0.8B: OVO-Bench, StreamingBench, TwinPast (<prefix>_{ovosb,fwd,tp}*_s*.jsonl)
  score.py judge-in-qwen35 <out prefix> <judge input jsonl>   2B / 0.8B: the StreamBench judge input (<prefix>_stb*_s*.jsonl)
The 2B / 0.8B scores read the question files in data/questions; TwinPast reads TWINPAST_DATA/data.jsonl."""
import collections, glob, json, os, sys

GROUP = {"real_time_visual_perception": "rt", "backward_tracking": "bw", "forward_active_responding": "fw"}
QDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "questions")


def rows(pattern):
    """The output lines of every file matching `pattern`, the last one per (bench, question id)."""
    out = {}
    for f in sorted(glob.glob(pattern, recursive=True)):
        for l in open(f):
            if l.strip():
                try:
                    x = json.loads(l)
                except json.JSONDecodeError:
                    continue                        # a line cut off by a kill: that question is asked again on a rerun
                out[(x.get("bench"), x.get("qid") or x.get("sample_id") or x.get("job_id"))] = x
    return out


def hit(x):
    return str(x["hit"]) in ("1", "True", "true", "1.0")


def ovo_score(items):
    """Items: (group, subtask, right) -> the official OVO-Bench score and the three group scores."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for g, s, r in items:
        by[g][s].append(bool(r))
    grp = {g: 100 * sum(sum(v) / len(v) for v in t.values()) / len(t) for g, t in by.items()}
    return (sum(grp.values()) / 3 if len(grp) == 3 else None), grp


def score_ovo(dirs):
    items = []
    for d in dirs:
        for x in rows(f"{d}/**/shards/predictions-*.jsonl").values():
            items.append((GROUP[x["task"]], x["subtask"], hit(x)))
    s, grp = ovo_score(items)
    return dict(score=s, groups=grp, n=len(items))


def score_mcq(d):
    h = [hit(x) for x in rows(f"{d}/**/shards/predictions-*.jsonl").values()]
    return dict(score=100 * sum(h) / len(h), n=len(h))


def streambench(files):
    first = {}
    for f in files:
        for l in open(f):
            if l.strip():
                x = json.loads(l); first.setdefault(x["qid"], x)
    by = collections.defaultdict(list)
    for x in first.values():
        by[x["class"]].append(str(x.get("llama_pred", "")).strip().lower() == "yes")
    return dict(score=sum(100 * sum(v) / len(v) for v in by.values()) / len(by), classes={c: round(100 * sum(v) / len(v), 2) for c, v in by.items()},
                n=len(first))


def twinpast(pred):
    """Pred: {"<pair_id>__<A|B>": letter}, scored against TWINPAST_DATA/data.jsonl with fixed denominators."""
    gold = {}
    for l in open(os.path.join(os.environ["TWINPAST_DATA"], "data.jsonl")):
        p = json.loads(l); gold[p["pair_id"]] = (p["answer_a"], p["answer_b"])
    right = both = 0
    for pid, (a, b) in gold.items():
        ra, rb = pred.get(f"{pid}__A") == a, pred.get(f"{pid}__B") == b
        right += ra + rb; both += ra and rb
    return dict(score=100 * right / (2 * len(gold)), pair_accuracy=100 * both / len(gold), answered=len(pred), branches=2 * len(gold))


def qwen35(prefix):
    q = {}
    for f in ("ovo_rt_bw_and_streamingbench.jsonl", "ovo_forward.jsonl", "twinpast.jsonl"):
        for l in open(os.path.join(QDIR, f)):
            x = json.loads(l); q[x["qid"]] = x
    ovo, sb, tp = [], [], {}
    for (b, qid), x in rows(f"{prefix}_ovosb*_s*.jsonl").items():
        r = x["runs"]["mega"]
        if b == "ovobench":
            ovo.append((GROUP[x["task"]], q[qid]["subtask"], r["right"]))
        else:
            sb.append(bool(r["right"]))
    for (b, qid), x in rows(f"{prefix}_fwd*_s*.jsonl").items():
        pred = str(x["runs"]["mega"].get("answer", "")).strip().lower()
        ovo.append(("fw", q[qid]["subtask"], pred.startswith(str(x["answer"]).strip().lower())))
    for (b, qid), x in rows(f"{prefix}_tp*_s*.jsonl").items():
        tp[qid] = x["runs"]["mega"].get("letter")
    out = {}
    s, grp = ovo_score(ovo)
    out["ovo"] = dict(score=s, groups=grp, n=len(ovo))
    out["streamingbench"] = dict(score=100 * sum(sb) / len(sb) if sb else None, n=len(sb))
    if tp:
        out["twinpast"] = twinpast(tp)
    return out


def judge_in_qwen35(prefix, out):
    q = {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(QDIR, "streambench.jsonl"))}
    with open(out, "w") as f:
        for (b, qid), x in sorted(rows(f"{prefix}_stb*_s*.jsonl").items(), key=lambda kv: kv[0][1]):
            f.write(json.dumps(dict(qid=qid, question=q[qid]["question"], label=q[qid]["answer"], predict=x["runs"]["mega"]["answer"],
                                    **{"class": q[qid]["task"]})) + "\n")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "ovo":
        r = score_ovo(args)
    elif cmd == "mcq":
        r = score_mcq(args[0])
    elif cmd == "streambench":
        r = streambench(args)
    elif cmd == "twinpast":
        r = twinpast({x["job_id"]: x["answer"] for x in rows(args[0]).values()})
    elif cmd == "qwen35":
        r = qwen35(args[0])
    elif cmd == "judge-in-qwen35":
        judge_in_qwen35(args[0], args[1]); r = dict(written=args[1])
    else:
        sys.exit(__doc__)
    print(json.dumps(r, indent=1))
