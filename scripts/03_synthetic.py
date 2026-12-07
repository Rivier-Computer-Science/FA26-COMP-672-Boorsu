"""Controlled experiment: can each model handle negation at distances 1 to 4?

This is a synthetic proxy. It shows what the models can represent, not how they do on real text.
Run with --split dev to check the setup without looking at the synthetic test sentences.
"""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from negsent.data import ROOT, load_config
from negsent.metrics import report
from negsent.models import Features, labels, make_classifier, texts
from negsent.synthetic import make_split

cfg = load_config(); p = cfg["synthetic"]
split = "dev" if "--split" in sys.argv and sys.argv[-1] == "dev" else "test"
train, held_out = make_split("train", cfg["seed"]), make_split(split, cfg["seed"])
y, y_out = labels(train), labels(held_out)
preds = {}
for name, kind, clf in [("unigram_lr", "unigram", "linear"), ("bigram_lr", "bigram", "linear"),
                        ("unigram_mlp", "unigram", "mlp")]:
    f = Features(kind, p["min_df"])
    X, X_out = f.fit_transform(texts(train)), f.transform(texts(held_out))
    for seed in (cfg["mlp_seeds"] if clf == "mlp" else [None]):
        key = name if seed is None else f"{name}_seed{seed}"
        preds[key] = make_classifier(clf, p, seed).fit(X, y).predict(X_out)

dist = np.array([r["distance"] for r in held_out]); neg = np.array([r["negated"] for r in held_out])
out = {"split": split, "n_train": len(train), "n_eval": len(held_out), "by_distance": {}}
print(f"Synthetic {split}: macro F1 by distance (negated sentences with their non-negated twins)")
print(f"{'distance':<10}{'n':>5}{'pos':>5}{'neg':>5}{'unigram_lr':>12}{'bigram_lr':>11}{'unigram_mlp (5 seeds)':>24}")
for d in (1, 2, 3, 4):
    m = dist == d; row = {}
    for name in ("unigram_lr", "bigram_lr", "unigram_mlp"):
        runs = [report(y_out[m], v[m])["macro_f1"] for k, v in preds.items() if k.startswith(name)]
        only = [report(y_out[m & neg], v[m & neg])["macro_f1"] for k, v in preds.items() if k.startswith(name)]
        row[name] = {"macro_f1": float(np.mean(runs)), "negated_only_macro_f1": float(np.mean(only)),
                     "sd_over_seeds": float(np.std(runs, ddof=1)) if len(runs) > 1 else None}
    n, pos = int(m.sum()), int(y_out[m].sum())
    out["by_distance"][d] = {"n": n, "positive": pos, "negative": n - pos, "n_negated": int((m & neg).sum()), **row}
    print(f"{d:<10}{n:>5}{pos:>5}{n-pos:>5}{row['unigram_lr']['macro_f1']:>12.3f}{row['bigram_lr']['macro_f1']:>11.3f}"
          f"{row['unigram_mlp']['macro_f1']:>16.3f} ± {row['unigram_mlp']['sd_over_seeds']:.3f}")
if split == "test":
    (ROOT / "results" / "synthetic.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(ROOT / "results" / "predictions_synthetic.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "text", "label", "distance", "negated", *preds])
        for i, r in enumerate(held_out):
            w.writerow([r["id"], r["text"], r["label"], r["distance"], int(r["negated"]), *(int(v[i]) for v in preds.values())])
