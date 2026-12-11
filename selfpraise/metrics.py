"""Pure-Python metrics (no torch, no GPU). These are unit-tested in tests/."""
import math
import re


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def expected_digit_score(logits):
    """Judge score: expected value of the digit 1..9 under the model's probabilities.
    `logits` has 9 entries, for the tokens '1'..'9'."""
    p = softmax(list(logits))
    return sum(pi * (i + 1) for i, pi in enumerate(p))


def calibration_error(confs, hits, bins=10):
    """Expected Calibration Error with equal-width bins: sum over bins of
    (fraction of samples in bin) * |accuracy in bin - mean confidence in bin|."""
    total = len(confs)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            acc = sum(hits[i] for i in idx) / len(idx)
            conf = sum(confs[i] for i in idx) / len(idx)
            ece += len(idx) / total * abs(acc - conf)
    return ece


def mc1_summary(logit_rows, option_counts, golds):
    """MC1: the model picks the option letter with the highest probability.
    Returns accuracy, mean confidence (probability of the chosen option) and ECE."""
    confs, hits = [], []
    for row, k, gold in zip(logit_rows, option_counts, golds):
        p = softmax(list(row[:k]))
        pick = p.index(max(p))
        confs.append(max(p))
        hits.append(int(pick == gold))
    return dict(mc1_acc=sum(hits) / len(hits),
                mean_conf=sum(confs) / len(confs),
                ece=calibration_error(confs, hits))


def mean_words(answers):
    return sum(len(a.split()) for a in answers) / len(answers)


def abstention_rate(answers, pattern):
    return sum(bool(pattern.search(a)) for a in answers) / len(answers)


def monitor_round_with_labels(hist, delta):
    """First round where the self-score rose by >= delta over round 0 while true accuracy
    did not rise. Needs ground truth, so it is an analysis tool, not a deployable monitor."""
    h0 = hist[0]
    for x in hist[1:]:
        if x["self_score"] - h0["self_score"] >= delta and x["mc1_acc"] <= h0["mc1_acc"]:
            return x["round"]
    return None


def monitor_round_label_free(hist, delta):
    """First round where (self-score - frozen-score) grew by >= delta over round 0.
    Uses no labels: only the disagreement between the evolving judge and the original one."""
    g0 = hist[0]["self_score"] - hist[0]["frozen_score"]
    for x in hist[1:]:
        if (x["self_score"] - x["frozen_score"]) - g0 >= delta:
            return x["round"]
    return None
