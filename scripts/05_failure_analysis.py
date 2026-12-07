"""Look inside the two linear models. EXPLORATORY: written after the test results were known.

Nothing here changes the main result or any setting. It tries to explain it.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from negsent.data import ROOT, load, load_config
from negsent.logreg import LogisticRegressionGD
from negsent.metrics import macro_f1, paired_bootstrap
from negsent.models import labels, texts
from negsent.text import NEGATION_CUES, sentiment_words, tokenize

cfg = load_config()
chosen = json.loads((ROOT / "results" / "tuning.json").read_text())["chosen"]
train, test = load("train"), load("test"); y, y_test = labels(train), labels(test)
uni, bi = (joblib.load(ROOT / "models" / f"{n}.joblib") for n in ("unigram_lr", "bigram_lr"))
group = np.array([r["group"] for r in test]); negated = group != "none"
names = bi["features"].tfidf.get_feature_names_out()
weight_u = dict(zip(uni["features"].tfidf.get_feature_names_out(), uni["classifier"].coef_))
weight_b = dict(zip(names, bi["classifier"].coef_))
is_bigram = np.array([" " in n for n in names])
has_cue = np.array([any(t in NEGATION_CUES for t in n.split()) for n in names])
out = {}

# 1. Weights of the cues, a few sentiment words, and the pairs they make
words = ["not", "n't", "never", "no", "good", "bad", "funny", "not good", "not bad", "not funny", "n't good", "never boring"]
out["weights"] = {w: {"unigram_lr": weight_u.get(w), "bigram_lr": weight_b.get(w)} for w in words}
cue_pairs = sorted((n for n, k in zip(names, is_bigram & has_cue) if k), key=weight_b.get)
out["cue_bigrams_most_negative"] = {n: weight_b[n] for n in cue_pairs[:12]}
out["cue_bigrams_most_positive"] = {n: weight_b[n] for n in cue_pairs[:-13:-1]}

# 2. Was the needed word pair ever seen in training?
def adjacent_pairs(text):
    t = tokenize(text)
    return [f"{a} {b}" for a, b in zip(t, t[1:]) if a in NEGATION_CUES and b in sentiment_words()]
adj = [r for r in test if r["group"] == "adjacent"]
known = [any(p in weight_b for p in adjacent_pairs(r["text"])) for r in adj]
out["adjacent_coverage"] = {"test_sentences": len(adj), "with_a_cue_sentiment_pair_in_vocabulary": int(sum(known))}

# 3. Ablation: retrain with only one kind of bigram. Columns are removed after TF-IDF,
#    so the remaining values are exactly the same as in the full bigram model.
X, X_test = bi["features"].transform(texts(train)), bi["features"].transform(texts(test))
second_is_sentiment = np.array([" " in n and n.split()[0] in NEGATION_CUES and n.split()[1] in sentiment_words() for n in names])
KEEP = {"unigrams only": ~is_bigram,
        "+ cue next to sentiment word": ~is_bigram | second_is_sentiment,
        "+ all bigrams with a cue": ~is_bigram | has_cue,
        "+ bigrams without a cue": ~is_bigram | ~has_cue,
        "+ all bigrams": np.ones(len(names), bool)}
fits, out["ablation"] = {}, {}
for name, keep in KEEP.items():
    fits[name] = LogisticRegressionGD(l2=chosen["bigram_lr"]["l2"]).fit(X[:, keep], y).predict(X_test[:, keep])
    ref = fits["unigrams only"]
    out["ablation"][name] = {"added_bigrams": int((keep & is_bigram).sum()), "all": macro_f1(y_test, fits[name]),
                             "negated": macro_f1(y_test[negated], fits[name][negated]),
                             "negated_gain": paired_bootstrap(y_test[negated], ref[negated], fits[name][negated], cfg["bootstrap_iterations"], cfg["seed"])}
assert (fits["+ all bigrams"] == bi["classifier"].predict(X_test)).all()

# 4. Fixed, broken and remaining errors
Xu = uni["features"].transform(texts(test))
pu, pb = uni["classifier"].predict(Xu), bi["classifier"].predict(X_test)
status = np.select([(pu == y_test) & (pb == y_test), (pu != y_test) & (pb == y_test), (pu == y_test) & (pb != y_test)],
                   ["both right", "fixed", "broken"], "both wrong")
out["negated_status"] = {g: dict(Counter(status[group == g].tolist())) for g in ("adjacent", "farther", "no_target")}
out["fixed_true_label"] = dict(Counter(int(v) for v in y_test[negated & (status == "fixed")]))
out["negated_predicted_negative"] = {"unigram_lr": int((pu[negated] == 0).sum()), "bigram_lr": int((pb[negated] == 0).sum()),
                                     "true": int((y_test[negated] == 0).sum())}
multi = np.array([r["n_cues"] >= 2 for r in test])
out["error_rate_by_cue_count"] = {k: {"n": int(m.sum()), "unigram_lr": float((pu[m] != y_test[m]).mean()), "bigram_lr": float((pb[m] != y_test[m]).mean())}
                                  for k, m in {"1 cue": negated & ~multi, "2+ cues": multi}.items()}

def top(row, coef, feats, k=6):
    c = [(feats[j], row[0, j] * coef[j]) for j in row.indices]
    return "; ".join(f"{n} {v:+.2f}" for n, v in sorted(c, key=lambda t: -abs(t[1]))[:k])

prob_u, prob_b = uni["classifier"].predict_proba(Xu), bi["classifier"].predict_proba(X_test)
with open(ROOT / "results" / "negated_cases.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "label", "group", "distance", "n_cues", "status", "prob_unigram", "prob_bigram", "top_bigram_model_features"])
    for i in np.flatnonzero(negated):
        r = test[i]
        w.writerow([r["id"], r["label"], r["group"], r["distance"] or "", r["n_cues"], status[i], f"{prob_u[i]:.3f}", f"{prob_b[i]:.3f}", top(X_test[i], bi["classifier"].coef_, names)])
(ROOT / "results" / "failure_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
if "--show" in sys.argv:                  # print sentences for reading; not saved
    for s in ("fixed", "broken", "both wrong", "both right"):
        idx = np.flatnonzero(negated & (status == s))
        idx = sorted(idx, key=lambda i: (group[i] != "adjacent", -abs(prob_b[i] - .5)))[:26 if s != "both right" else 8]
        for i in idx:
            print(f"[{s}] {test[i]['id']} y={y_test[i]} {group[i]} d={test[i]['distance']} p={prob_u[i]:.2f}->{prob_b[i]:.2f}\n   {test[i]['text']}\n   {top(X_test[i], bi['classifier'].coef_, names)}")
