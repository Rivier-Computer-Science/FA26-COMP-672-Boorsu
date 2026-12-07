"""Download SST-2, fix the splits, tag negation, and report counts and class balance."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from negsent.data import ROOT, SPLITS, balance, clean_splits, download, load_config

download(load_config())
splits, dropped = clean_splits()
(ROOT / "data" / "splits").mkdir(exist_ok=True)
summary = {"dropped_duplicates": dropped}
for split in SPLITS:
    rows = splits[split]
    with open(ROOT / "data" / "splits" / f"{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "label", "n_cues", "distance", "group"],
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    negated = [r for r in rows if r["n_cues"]]
    summary[split] = {"all": balance(rows), "negated": balance(negated),
                      "not_negated": balance([r for r in rows if not r["n_cues"]])}
    for g in ("adjacent", "farther", "no_target"):
        summary[split][g] = balance([r for r in negated if r["group"] == g])
(ROOT / "results" / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

print(f"{'split':<7}{'subset':<13}{'n':>6}{'pos':>6}{'neg':>6}{'% pos':>8}")
for split in SPLITS:
    for name, b in summary[split].items():
        print(f"{split:<7}{name:<13}{b['n']:>6}{b['positive']:>6}{b['negative']:>6}{b['percent_positive']:>8}")
print("Duplicates removed:", {k: len(v) for k, v in dropped.items()})
