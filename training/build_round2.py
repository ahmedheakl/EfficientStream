"""The 4B's round-2 records.

records  The record set round 2 trains on: alert, QA and ViSpeak records drawn from a pool of prepared records that no earlier
         stage trained on, plus multi-occurrence alert and QA records.
         1. A draw from the pool (seed 0): every state-monitoring alert (a "tell / remind / notify / alert me when" request
            about something coming into view), every anomaly-QA record, 600 counting records, 600 step-wise descriptions (a
            request that names steps), and uniformly drawn records up to 3,000; plus the fresh ViSpeak records.
         2. Three task-stratified slices of 1,000 (per task its records sorted by ref, shuffled with one seed-0 generator,
            quotas in proportion to the task's size); the first slice is used, without its counting and description
            records (alert, QA and ViSpeak records remain).
         3. Multi-occurrence records from the pool records the draw left: counting records become "alert me every time"
            requests (an answer at every labeled occurrence), and with the alert / QA records answered at least twice they keep
            the longest run of labeled answers from the first one whose gaps are all at least 10 s (2 or more); a shorter run
            ends the clip 3 s before the next labeled answer and at least 2 s after the last kept one, with no appended seconds.
train    After the start model's greedy rollouts on these records (rollout.py --greedy) and correct.py corrections: on
         alert, anomaly-QA and multi-occurrence records, the wrong answers after the record's first labeled answer are dropped,
         so those seconds stay anchored to the start model.
usage: python training/build_round2.py records --pool <jsonl> --vispeak <jsonl> --used <jsonl> [<jsonl> ...] --out <jsonl>
       python training/build_round2.py train --records <corrections jsonl> --out <jsonl>
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

VISIBLE = re.compile(r"\b(is|are|becomes?|gets?|comes?)\s+(currently\s+)?(visible|in view|on screen|in the (scene|frame|shot))\b|"
                     r"\b(appears?|shows? up|comes? into view|enters? the (scene|frame|view))\b|\bwhen you (see|spot|notice)\b", re.I)
REMIND = re.compile(r"\b(remind|notify|alert|tell|let)\s+me\b.*\bwhen\b|\bwhen\b.*\b(remind|notify|alert)\s+me\b", re.I)
STEPS = re.compile(r"\b(step|steps|procedure|instruction|next action|stage)\b", re.I)
SLICES, SLICE_SIZE = 3, 1000
SAMPLED_TASKS = {"Active counting", "Continuous description"}       # left out of the round
ALERT_TASKS = ("Alerts and reminders", "Anomaly QA")
COUNTING = re.compile(r"^Track occurrences of the following activity and report the cumulative count immediately after every occurrence:"
                      r"\s*(.+?)\.?\s*$")
ASK = ["Alert me every time this activity happens: {a}.", "Let me know each time you see this: {a}.",
       "Tell me whenever this happens: {a}.", "Notify me every time the following activity occurs: {a}."]
SAY = [("{A} is happening now.", "{A} is happening again."), ("There it is: {a}.", "There it is again: {a}."),
       ("Alert: {a}.", "Alert: {a} again.")]
GAP, MARGIN, TAIL = 10.0, 3.0, 2.0


def task(r):
    return (r.get("classification") or {}).get("task") or r.get("ttype")


def text(r):
    return " ".join(p.get("text") or "" for p in r.get("prompts") or [] if isinstance(p, dict))


def labeled_times(r):
    return sorted(float(e["at"]) for e in r["timeline"] if e.get("type") == "response" and e.get("at") is not None)


def draw(fresh):
    """Step 1 without the ViSpeak records: the shares in their order (a record can be in two of the first two shares)."""
    rng = random.Random(0)
    count = [r for r in fresh if r.get("ttype") == "Active_counting"]
    desc = [r for r in fresh if r.get("ttype") == "Continuous_description"]
    steps = [r for r in desc if STEPS.search(text(r))]
    pick = dict(state=[r for r in fresh if VISIBLE.search(text(r)) and REMIND.search(text(r))],
                anomaly=[r for r in fresh if r.get("ttype") == "Anomaly_QA"])
    taken = {r["ref"] for v in pick.values() for r in v}
    pick["counting"] = rng.sample([r for r in count if r["ref"] not in taken], 600)
    taken |= {r["ref"] for r in pick["counting"]}
    s = [r for r in steps if r["ref"] not in taken]
    s = rng.sample(s, min(600, len(s)))
    if len(s) < 600:
        s += rng.sample([r for r in desc if r not in s and r["ref"] not in taken], 600 - len(s))
    pick["step-wise"] = s
    taken = {r["ref"] for v in pick.values() for r in v}
    pick["rest"] = rng.sample([r for r in fresh if r["ref"] not in taken], 3000 - len(taken))
    return [r for k in ("state", "anomaly", "counting", "step-wise", "rest") for r in pick[k]]


def first_slice(recs):
    """Step 2: the first of SLICES task-stratified slices of SLICE_SIZE records."""
    by = collections.defaultdict(list)
    for r in recs:
        by[task(r)].append(r)
    total = sum(len(v) for v in by.values())
    take = min(SLICE_SIZE * SLICES, total)
    quota = {t: take * len(v) / total for t, v in by.items()}
    q = {t: int(x) for t, x in quota.items()}
    for t in sorted(quota, key=lambda t: quota[t] - q[t], reverse=True)[:take - sum(q.values())]:
        q[t] += 1                                           # largest remainders
    rng, out = random.Random(0), []
    for t in sorted(by):
        rs = sorted(by[t], key=lambda r: r["ref"])
        rng.shuffle(rs)
        rs = rs[:q[t]]
        out += rs[:len(rs) // SLICES]
    return out


def alert_each_time(r):
    """A counting record as an "alert me every time" request on the same video and labels (wording seeded by its ref)."""
    m = COUNTING.match(r["prompts"][0]["text"].strip())
    if not m or len(r["prompts"]) != 1:
        return None
    a = m.group(1).strip()
    rng = random.Random(int(hashlib.md5(r["ref"].encode()).hexdigest(), 16))
    ask, (first, again) = rng.choice(ASK), rng.choice(SAY)
    x = json.loads(json.dumps(r))
    x["prompts"] = [dict(r["prompts"][0], text=ask.format(a=a))]
    k = 0
    for e in x["timeline"]:
        if e.get("type") == "response" and e.get("at") is not None:
            e["text"] = " " + (first if k == 0 else again).format(a=a, A=a[:1].upper() + a[1:])
            k += 1
    x.update(ref=r["ref"] + "#alert_multi", ttype="Alerts_multi", task_key=r["task_key"].rsplit("/", 1)[0] + "/Alerts_multi")
    if isinstance(x.get("classification"), dict):
        x["classification"] = dict(x["classification"], task="Alerts and reminders (multi-occurrence, built)")
    n = D.messages(x, D.n_rounds(x), "")[1].count(D.RESP)
    if labeled_times(x) != labeled_times(r) or n != D.messages(r, D.n_rounds(r), "")[1].count(D.RESP) or n < 2:
        return None
    return x


def repeats(r):
    """Step 3's run rule: the record whole, cut, or None."""
    if len(r.get("prompts") or []) != 1 or r["prompts"][0].get("kind", "text") != "text":
        return None
    t = labeled_times(r)
    k = 1
    while k < len(t) and t[k] - t[k - 1] >= GAP:
        k += 1
    if k == len(t) and k >= 2:
        return r
    while k >= 2 and t[k] - MARGIN < t[k - 1] + TAIL:     # no room between the last kept answer and the next one
        k -= 1
    if k < 2:
        return None
    kept, timeline = 0, []
    for e in r["timeline"]:
        if e.get("type") == "response" and e.get("at") is not None:
            if kept == k:
                break
            kept += 1
        elif kept == k and e.get("type") == "standby":      # the run-up to the cut answer stays </Silence>
            continue
        timeline.append(e)
    end = t[k] - MARGIN
    lo = min(a for a, _ in r["video_ranges"])
    return dict(r, timeline=timeline, end=float(end), ext_b=0, video_ranges=[[lo, float(end)]])


def multi_occurrence(rest):
    counting = [x for x in (alert_each_time(r) for r in rest if r.get("ttype") == "Active_counting") if x is not None]
    answered = []
    for r in rest:
        if task(r) in SAMPLED_TASKS:
            continue
        t, n, last = labeled_times(r), 0, -1e9
        for x in t:                                         # answered at least twice, at least 3 s apart
            if x - last >= 3:
                n, last = n + 1, x
        if n >= 2:
            answered.append(r)
    out = []
    for r in counting + answered:
        x = repeats(r)
        if x is None:
            continue
        t = labeled_times(x)
        assert D.messages(x, D.n_rounds(x), "")[1].count(D.RESP) == len(t) and t[-1] <= float(x["end"]), x["ref"]
        out.append(dict(x, multi_occurrence=True, ttype=x.get("ttype") or "multi"))
    return out


def records(args):
    used = {json.loads(line)["ref"] for f in args.used for line in open(f)}
    pool = [json.loads(line) for line in open(args.pool)]
    fresh = [r for r in pool if r["ref"] not in used]
    drawn = draw(fresh)
    vispeak = [r for r in map(json.loads, open(args.vispeak)) if r["ref"] not in used]
    kept = [r for r in first_slice(drawn + vispeak) if task(r) not in SAMPLED_TASKS]
    taken = {r["ref"] for r in drawn}
    multi = multi_occurrence([r for r in fresh if r["ref"] not in taken])
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept + multi)
    print(f"round 2: {len(kept)} alert, QA and ViSpeak records + {len(multi)} multi-occurrence records -> {args.out}; "
          f"tasks {dict(collections.Counter(task(r) for r in kept))}")


def train(args):
    out, dropped = [], 0
    for line in open(args.records):
        r = json.loads(line)
        own = r.get("own_answers") or []
        if r.get("multi_occurrence") or task(r) in ALERT_TASKS:
            first = D.answer_seconds(r)
            keep = [w for w in own if not (first and math.ceil(float(w[0])) - 1 > first[0])]
            dropped += len(own) - len(keep)
            own = keep
        x = dict(r, own_answers=own)
        tags = D.messages(x, D.n_rounds(x), "", own=True)[1]
        assert sum(t.startswith(D.OWN) for t in tags) == len(own), r["ref"]
        out.append(x)
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    print(f"round 2: {len(out)} records, {dropped} wrong answers after a first labeled answer dropped, "
          f"{sum(len(x['own_answers']) for x in out)} kept -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("records")
    a.add_argument("--pool", required=True, help="prepared records (prepare_frames.py)")
    a.add_argument("--vispeak", required=True, help="prepared fresh ViSpeak records (select_vispeak.py --seed 1)")
    a.add_argument("--used", nargs="+", required=True, help="record files of the earlier stages")
    a.add_argument("--out", required=True)
    b = sub.add_parser("train")
    b.add_argument("--records", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    records(args) if args.cmd == "records" else train(args)
