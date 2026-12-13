"""Corrections for an on-policy round, from the start model's rollouts (rollout.py).

corrections  Each answer the start model gave while streaming a record (in second k) is sorted by one rule against the
             record's labeled answers (labeled at t: second ceil(t) - 1):
               - at a labeled answer's second or up to 2 s before it: right;
               - 1-2 s after a labeled answer, or 2-4 s before one: no target;
               - otherwise wrong: it enters the record's history at its second as </Response> + its text, and its decision
                 token is trained to that second's labeled quiet state (train.py --stage round).
             At most 2 x max(1, labeled answers) wrong answers per record, the earliest kept -> rec["own_answers"].
             Every record is checked: its own-answer turns replace only quiet turns, the turn count unchanged.
onset        (the small models' round) A record whose wrong answers include one before its first labeled answer lists that
             answer's second in rec["onset_rounds"]; train.py --onset_weight weights its decision token. No target is added:
             the answer is learned in any case.
usage: python training/correct.py corrections --records <jsonl> --rollouts <dir> --out <jsonl>
       python training/correct.py onset --records <jsonl> --out <jsonl>
"""
import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

CAP = 2           # wrong answers kept per labeled answer (at least one labeled answer counted)
RIGHT_BEFORE = 2  # s before a labeled answer that still count as right
LATE = 2          # s after a labeled answer with no target
EARLY_BAND = 4    # s before a labeled answer up to which an answer gets no target


def wrong_answers(rec, answers):
    labeled = D.answer_seconds(rec)
    wrong = []
    for t, text in answers:
        k = math.ceil(float(t)) - 1
        if any(0 <= kl - k <= RIGHT_BEFORE for kl in labeled) or any(-LATE <= kl - k < 0 for kl in labeled) \
                or any(RIGHT_BEFORE < kl - k <= EARLY_BAND for kl in labeled):
            continue
        wrong.append([t, text])
    return wrong[:int(CAP * max(1, len(labeled)))]


def check(rec):
    """The own-answer turns replace only quiet turns, with that state as their target; the turn count is unchanged."""
    n = D.n_rounds(rec)
    _, plain = D.messages(rec, n, "")
    _, own = D.messages(rec, n, "", own=True)
    diff = [(a, b) for a, b in zip(plain, own) if a != b]
    return len(plain) == len(own) and len(diff) == len(rec["own_answers"]) and \
        all(b.startswith(D.OWN) and a in (D.SIL, D.STBY) and b[len(D.OWN):] == a for a, b in diff)


def corrections(args):
    answers = {}
    for f in sorted(glob.glob(os.path.join(args.rollouts, "rollout_*.jsonl"))):
        for line in open(f):
            d = json.loads(line)
            answers[d["ref"]] = d["answers"]
    recs = [json.loads(line) for line in open(args.records)]
    missing = [r["ref"] for r in recs if r["ref"] not in answers]
    assert not missing, f"{len(missing)} records without a rollout"
    out, bad = [], []
    for r in recs:
        x = dict(r, own_answers=wrong_answers(r, answers[r["ref"]]))
        if not check(x):
            bad.append(r["ref"])
        out.append(x)
    assert not bad, f"{len(bad)} records whose own answers replace a non-quiet turn: {bad[:3]}"
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    n = len(out)
    print(f"corrections: {n} records, {sum(len(x['own_answers']) for x in out) / n:.2f} wrong answers kept per record -> {args.out}")


def onset(args):
    out, paired = [], 0
    for line in open(args.records):
        r = json.loads(line)
        labeled = D.answer_seconds(r)
        if labeled and any(math.ceil(float(t)) - 1 < labeled[0] for t, _ in r.get("own_answers") or []):
            k0, qt = labeled[0], D.request_second(r)
            msgs, tags = D.messages(r, D.n_rounds(r), "", own=True)
            turns = [m for m in msgs if m["role"] == "assistant"]
            j = k0 - qt
            assert 0 <= j < len(tags) and tags[j] == D.RESP and turns[j]["content"] == D.gold(k0, r), (r["ref"], k0)
            r = dict(r, onset_rounds=[k0])
            paired += 1
        out.append(r)
    with open(args.out, "w") as fo:
        fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    print(f"onset: {paired} of {len(out)} records list their first labeled answer -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corrections")
    c.add_argument("--records", required=True)
    c.add_argument("--rollouts", required=True)
    c.add_argument("--out", required=True)
    o = sub.add_parser("onset")
    o.add_argument("--records", required=True)
    o.add_argument("--out", required=True)
    a = ap.parse_args()
    corrections(a) if a.cmd == "corrections" else onset(a)
