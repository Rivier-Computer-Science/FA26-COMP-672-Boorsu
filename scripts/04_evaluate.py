"""Final evaluation on the SST-2 test set, with the settings fixed in results/tuning.json."""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from negsent.data import ROOT, load, load_config
from negsent.metrics import bootstrap_differences, interval, macro_f1, paired_bootstrap, report
from negsent.models import SYSTEMS, Features, labels, make_classifier, texts

cfg = load_config(); it, seed = cfg["bootstrap_iterations"], cfg["seed"]
chosen = json.loads((ROOT / "results" / "tuning.json").read_text())["chosen"]
train, test = load("train"), load("test")
y, y_test = labels(train), labels(test)
group = np.array([r["group"] for r in test])
SUBSETS = {"all": np.ones(len(test), bool), "negated": group != "none", "not_negated": group == "none",
           "adjacent": group == "adjacent", "farther": group == "farther", "no_target": group == "no_target"}

preds, probs, cost = {}, {}, {}
(ROOT / "models").mkdir(exist_ok=True)
for name, (kind, clf) in SYSTEMS.items():
    p = chosen[name]
    started = time.perf_counter()
    f = Features(kind, p["min_df"], cfg["svd_dim"], seed)
    X = f.fit_transform(texts(train)); X_test = f.transform(texts(test))
    feature_s = time.perf_counter() - started
    for s in (cfg["mlp_seeds"] if clf == "mlp" else [None]):
        started = time.perf_counter()
        model = make_classifier(clf, p, s).fit(X, y)
        key = name if s is None else f"{name}_seed{s}"
        cost.setdefault(name, {"n_features": X.shape[1], "feature_seconds": feature_s,
                               "train_seconds": time.perf_counter() - started})
        probs[key] = model.predict_proba(X_test); preds[key] = (probs[key] >= .5).astype(int)
    if clf == "linear" and kind != "svd":
        joblib.dump({"features": f, "classifier": model}, ROOT / "models" / f"{name}.joblib", compress=3)

# Scores for every system on every subset
scores = {}
for name in SYSTEMS:
    runs = [k for k in preds if k == name or k.startswith(name + "_seed")]
    scores[name] = {}
    for sub, m in SUBSETS.items():
        r = [report(y_test[m], preds[k][m]) for k in runs]
        f1s = [v["macro_f1"] for v in r]
        scores[name][sub] = r[0] if len(r) == 1 else {
            "n": r[0]["n"], "positive": r[0]["positive"], "negative": r[0]["negative"], "macro_f1": float(np.mean(f1s)),
            "sd_over_seeds": float(np.std(f1s, ddof=1)), "macro_f1_per_seed": f1s}

# Main comparison: paired difference in macro F1
base, new = preds["unigram_lr"], preds["bigram_lr"]
main = {sub: paired_bootstrap(y_test[m], base[m], new[m], it, seed) for sub, m in SUBSETS.items()}
a, b = SUBSETS["adjacent"], SUBSETS["farther"]
# Separate sentences, so the two groups are resampled independently (different seeds)
gap = bootstrap_differences(y_test[a], base[a], new[a], it, seed) - bootstrap_differences(y_test[b], base[b], new[b], it, seed + 1)
gap = {"difference": main["adjacent"]["difference"] - main["farther"]["difference"], "ci95": interval(gap)}
d = main["negated"]
verdict = {"gain_at_least_0.03": d["difference"] >= .03, "ci_excludes_zero": d["ci95"][0] > 0 or d["ci95"][1] < 0}
verdict["success"] = all(verdict.values())

out = {"scores": scores, "bigram_minus_unigram_macro_f1": main, "adjacent_gain_minus_farther_gain": gap,
       "success_criterion": verdict, "cost": cost,
       "majority_class_macro_f1": {s: max(macro_f1(y_test[m], np.full(m.sum(), c)) for c in (0, 1)) for s, m in SUBSETS.items()},
       "hardware": {"cpus": os.cpu_count(), "machine": platform.machine(), "python": platform.python_version()}}
(ROOT / "results" / "test_results.json").write_text(json.dumps(out, indent=1) + "\n")
with open(ROOT / "results" / "predictions_test.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["id", "label", "group", "distance", *preds, "prob_unigram_lr", "prob_bigram_lr"])
    for i, r in enumerate(test):
        w.writerow([r["id"], r["label"], r["group"], "" if r["distance"] is None else r["distance"],
                    *(int(v[i]) for v in preds.values()), f"{probs['unigram_lr'][i]:.4f}", f"{probs['bigram_lr'][i]:.4f}"])

lines = ["# Test results", "", "Macro F1. Neural networks show the mean ± standard deviation over 5 seeds.", "",
         "| Subset | n | Positive | Negative | " + " | ".join(SYSTEMS) + " |", "|---|" + "---|" * (3 + len(SYSTEMS))]
for sub in SUBSETS:
    s = scores["unigram_lr"][sub]
    cells = [f"{scores[n][sub]['macro_f1']:.3f}" + (f" ± {scores[n][sub]['sd_over_seeds']:.3f}" if "sd_over_seeds" in scores[n][sub] else "") for n in SYSTEMS]
    lines.append(f"| {sub} | {s['n']} | {s['positive']} | {s['negative']} | " + " | ".join(cells) + " |")
lines += ["", "## Bigram minus unigram: paired difference in macro F1", "",
          "| Subset | n | Positive | Negative | Difference | 95% interval | Fixed | Broken |", "|---|---|---|---|---|---|---|---|"]
for sub, r in main.items():
    s = scores["unigram_lr"][sub]
    lines.append(f"| {sub} | {s['n']} | {s['positive']} | {s['negative']} | {r['difference']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['fixed_by_new']} | {r['broken_by_new']} |")
lines += ["", f"Adjacent gain minus farther gain: {gap['difference']:+.3f}, 95% interval [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}]", "",
          f"Success criterion met: **{'yes' if verdict['success'] else 'no'}** (gain of at least 0.03: {verdict['gain_at_least_0.03']}; interval excludes zero: {verdict['ci_excludes_zero']})", "",
          "## Cost", "", "| System | Features | Training time (s) |", "|---|---|---|"]
lines += [f"| {n} | {c['n_features']:,} | {c['train_seconds']:.2f} |" for n, c in cost.items()]
(ROOT / "results" / "test_results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
