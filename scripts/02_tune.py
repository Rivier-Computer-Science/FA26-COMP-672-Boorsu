"""Choose settings on the dev set. This script never reads the test set."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from negsent.data import ROOT, load, load_config
from negsent.metrics import macro_f1
from negsent.models import SYSTEMS, Features, SmallMLP, labels, make_classifier, texts

cfg = load_config(); grid = cfg["tuning"]
train, dev = load("train"), load("dev")
y, y_dev = labels(train), labels(dev)
neg = [i for i, r in enumerate(dev) if r["n_cues"]]
log, best = [], {}


def record(system, params, pred):
    log.append({"system": system, **params, "dev_macro_f1": macro_f1(y_dev, pred),
                "dev_negated_macro_f1": macro_f1(y_dev[neg], pred[neg])})


def choose(system):
    """Highest overall dev macro F1. On a tie, the setting listed first wins."""
    top = max((r for r in log if r["system"] == system), key=lambda r: r["dev_macro_f1"])
    best[system] = {k: v for k, v in top.items() if k != "system"}


def featurize(kind, min_df):
    f = Features(kind, min_df, cfg["svd_dim"], cfg["seed"])
    return f.fit_transform(texts(train)), f.transform(texts(dev))


started = time.perf_counter()
# The baseline picks the vocabulary cut-off, and every other system reuses it.
# So bigram_lr has exactly the baseline's words plus word pairs.
for system, (kind, clf) in SYSTEMS.items():
    for min_df in (grid["min_df"] if system == "unigram_lr" else [best["unigram_lr"]["min_df"]]):
        X, X_dev = featurize(kind, min_df)
        if clf == "linear":
            for l2 in grid["l2"]:
                model = make_classifier(clf, {"l2": l2}).fit(X, y)
                assert model.converged_, (system, l2)
                record(system, {"min_df": min_df, "l2": l2}, model.predict(X_dev))
        else:
            for hidden in grid["hidden"]:
                SmallMLP(hidden, grid["max_epochs"], grid["tuning_seed"]).fit(X, y, lambda e, m: record(
                    system, {"min_df": min_df, "hidden": hidden, "epochs": e}, m.predict(X_dev)))
    choose(system)
    print(system, best[system], flush=True)

(ROOT / "results" / "tuning.json").write_text(json.dumps({"chosen": best, "all_trials": log}, indent=1) + "\n")
print(f"Tuning took {time.perf_counter() - started:.0f} s")
