"""Make the three figures from the saved result files."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from negsent.data import ROOT

R = ROOT / "results"; (R / "figures").mkdir(exist_ok=True)
read = lambda n: json.loads((R / n).read_text())


def save(fig, name):
    fig.tight_layout(); fig.savefig(R / "figures" / name, dpi=200); plt.close(fig)


syn = read("synthetic.json")["by_distance"]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for name, label, style in [("unigram_mlp", "Unigram neural network", "^:"), ("bigram_lr", "Bigram logistic regression", "s-"),
                           ("unigram_lr", "Unigram logistic regression", "o--")]:
    ax.plot([int(d) for d in syn], [v[name]["macro_f1"] for v in syn.values()], style, label=label)
ax.set(xlabel="Distance from negation word to adjective (1 = adjacent)", ylabel="Macro F1", ylim=(.4, 1.05), xticks=[1, 2, 3, 4],
       title="Synthetic sentences (288 per distance)")
ax.legend(loc="center right", bbox_to_anchor=(1, .72), fontsize=8)
save(fig, "fig1_synthetic_distance.png")


def forest(rows, title, name, xlabel):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (label, r) in enumerate(rows):
        d = r["difference"]
        ax.errorbar(d, i, xerr=[[max(0, d - r["ci95"][0])], [max(0, r["ci95"][1] - d)]], fmt="o", color="C0", capsize=4)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(range(len(rows)), [l for l, _ in rows]); ax.invert_yaxis()
    ax.set(xlabel=xlabel, title=title)
    save(fig, name)


test = read("test_results.json"); s = test["scores"]["unigram_lr"]
label = {"all": "All", "not_negated": "Not negated", "negated": "Negated", "adjacent": "  adjacent",
         "farther": "  farther", "no_target": "  no target"}
forest([(f"{label[k]} (n={s[k]['n']}, {100*s[k]['positive']/s[k]['n']:.0f}% positive)", test["bigram_minus_unigram_macro_f1"][k]) for k in label],
       "Effect of adding bigrams, SST-2 test", "fig2_real_gain.png", "Difference in macro F1 (bigram - unigram), 95% interval")
ab = read("failure_analysis.json")["ablation"]
forest([(f"{k} ({v['added_bigrams']:,})", v["negated_gain"]) for k, v in ab.items() if k != "unigrams only"],
       "Which bigrams help on negated sentences?", "fig3_ablation.png", "Gain in macro F1 over unigrams only, 95% interval")
