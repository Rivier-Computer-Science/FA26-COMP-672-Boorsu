"""Macro F1, class-level scores and the paired bootstrap."""
import numpy as np


def _f1(tp, fp, fn):
    total = 2 * tp + fp + fn
    return np.where(total > 0, 2 * tp / np.maximum(total, 1), 0.0)


def macro_f1(y, p):
    """Average of the F1 for positive and the F1 for negative. An F1 of 0/0 counts as 0."""
    y, p = np.asarray(y), np.asarray(p)
    tp, tn = np.sum((y == 1) & (p == 1)), np.sum((y == 0) & (p == 0))
    fp, fn = np.sum((y == 0) & (p == 1)), np.sum((y == 1) & (p == 0))
    return float((_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2)


def report(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp, tn = int(np.sum((y == 1) & (p == 1))), int(np.sum((y == 0) & (p == 0)))
    fp, fn = int(np.sum((y == 0) & (p == 1))), int(np.sum((y == 1) & (p == 0)))
    ratio = lambda a, b: a / b if b else 0.0
    return {"n": len(y), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
            "macro_f1": macro_f1(y, p), "accuracy": ratio(tp + tn, len(y)),
            "precision_pos": ratio(tp, tp + fp), "recall_pos": ratio(tp, tp + fn),
            "precision_neg": ratio(tn, tn + fn), "recall_neg": ratio(tn, tn + fp),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def bootstrap_differences(y, base, new, iterations=10000, seed=17):
    """Macro F1(new) - macro F1(base) on each resample.

    The unit is the sentence. A picked sentence brings its label and both
    predictions with it, so the comparison stays paired.
    """
    y, base, new = map(np.asarray, (y, base, new))
    n = len(y)
    # There are only 8 kinds of sentence (label x base x new), so drawing n sentences
    # with replacement is the same as drawing how many of each kind we get.
    kind = y * 4 + base * 2 + new
    counts = np.random.default_rng(seed).multinomial(n, np.bincount(kind, minlength=8) / n, size=iterations)
    c = counts.reshape(iterations, 2, 2, 2)                 # label, base, new

    def score(t):                                           # t: iterations, label, prediction
        tp, fp, fn, tn = t[:, 1, 1], t[:, 0, 1], t[:, 1, 0], t[:, 0, 0]
        return (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2

    return score(c.sum(axis=2)) - score(c.sum(axis=3))


def interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def paired_bootstrap(y, base, new, iterations=10000, seed=17):
    return {"difference": macro_f1(y, new) - macro_f1(y, base),
            "ci95": interval(bootstrap_differences(y, base, new, iterations, seed)),
            "fixed_by_new": int(np.sum((np.asarray(base) != y) & (np.asarray(new) == y))),
            "broken_by_new": int(np.sum((np.asarray(base) == y) & (np.asarray(new) != y)))}
