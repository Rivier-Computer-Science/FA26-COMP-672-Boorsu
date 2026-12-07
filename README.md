# Handling negation in text classification

COMP-672 final project.

**Question.** Does adding bigrams (word pairs) to a TF-IDF logistic regression help it
classify negated sentences, and does that help disappear when the negation word is
farther from the sentiment word?

## Main results

| Test data | n | Positive / negative | Unigram macro F1 | Bigram macro F1 | Paired difference (95% interval) |
|---|---|---|---|---|---|
| SST-2, all | 1,821 | 909 / 912 | 0.804 | 0.803 | -0.001 [-0.013, +0.011] |
| **SST-2, negated** | 322 | 120 / 202 | 0.695 | 0.756 | **+0.061 [+0.029, +0.096]** |
| adjacent (distance 1) | 52 | 19 / 33 | 0.727 | 0.710 | -0.018 [-0.096, +0.058] |
| farther (distance 2+) | 153 | 70 / 83 | 0.681 | 0.749 | +0.068 [+0.020, +0.119] |
| no sentiment word after the cue | 117 | 31 / 86 | 0.685 | 0.780 | +0.095 [+0.037, +0.162] |

- **Success criterion met.** It asked for a gain of at least 3 macro F1 points on negated
  sentences, with an interval that excludes zero. There is no gain over the whole test set.
- **Synthetic sentences: the expected pattern.** Bigrams score 1.00 when the cue is adjacent
  and 0.68 to 0.76 at distances 2 to 4. A small neural network scores 1.00 at every distance.
- **Real reviews: not the expected pattern.** The gain is in the farther and no-target groups,
  not the adjacent one. The adjacent group is small, and the interval for the gap between
  the two gains just includes zero (-0.086 [-0.178, +0.003]), so this is not settled.
- **Why.** Most of the gain comes from bigrams with no negation word in them. The model got
  better at sentences that contain negation, but did not learn a rule for negation.
  See [docs/failure_analysis.md](docs/failure_analysis.md).

All scores, including the SVD and neural network grid: [results/test_results.md](results/test_results.md).

## Run it

Python 3.11 to 3.13 (tested on 3.13). CPU only. Internet is needed once, for the data (1 MB).

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python run_all.py                # everything, about 1 to 2 minutes
    python -m pytest                 # tests
    python predict.py "The sensor is not good." "It never fails to engage us"

`run_all.py` runs these in order:

| Script | What it does | Writes to `results/` |
|---|---|---|
| `01_prepare_data.py` | Download, check, split, tag negation, count classes | `data_summary.json` (and `data/splits/`) |
| `02_tune.py` | Choose settings on dev only | `tuning.json` |
| `03_synthetic.py` | Controlled test at distances 1 to 4 | `synthetic.json`, `predictions_synthetic.csv` |
| `04_evaluate.py` | Final test scores, bootstrap, saved models | `test_results.*`, `predictions_test.csv` |
| `05_failure_analysis.py` | Weights, ablation, error groups (add `--show` to read sentences) | `failure_analysis.json`, `negated_cases.csv` |
| `06_figures.py` | Figures | `figures/` |

## What is in the repository

    config.json      seeds, search grid, data address and checksums
    negsent/         text.py (tokenizer, negation tags), data.py, synthetic.py,
                     logreg.py (own logistic regression), models.py, metrics.py
    scripts/         the six steps above
    tests/           unit tests
    data/            data notes and the exact example IDs in each split
    docs/            analysis plan (written before the test run) and failure analysis
    models/          the two trained linear models
    predict.py       classify new sentences
    report/          written report (PDF and Word)
    presentation/    slides with speaker notes

## Method and textbook chapters

Chapters are from Jurafsky and Martin, *Speech and Language Processing*, August 2026 draft.

| Choice | Chapter | Why |
|---|---|---|
| Tokenizer that keeps `n't`; unigrams or unigrams + bigrams | 2, Words and Tokens | scikit-learn's default tokenizer deletes `n't`. A bigram puts "not good" in one feature. |
| Logistic regression, cross-entropy, gradient descent | 4, Logistic Regression | Each feature has one weight we can read. The score is a sum, so "not" cannot flip "good" unless a feature contains both. |
| 16-dimension SVD of TF-IDF | 5, Embeddings | Tests whether short dense vectors keep enough detail for negation. They do not (0.566 on negated). |
| One hidden layer | 6, Neural Networks | Can learn that two words together mean something different, at any distance. |

**Written for this project:** logistic regression (loss, gradient, training loop), tokenizer,
negation tagging, synthetic corpus, macro F1 and the bootstrap.
**Used unchanged:** scikit-learn TF-IDF, TruncatedSVD and MLPClassifier; the VADER word list.
No pretrained model is used.

**Settings.** The baseline chose `min_df=2`, and all systems share it. Both linear models
then chose `l2=0.0001`, so they differ only in the bigrams. Neural networks use seeds 0 to 4.
Everything else uses seed 17.

**Uncertainty.** Paired bootstrap over test sentences, 10,000 resamples. It covers the choice of
test sentences, not retraining on other data. Seeds cover the randomness of the neural networks.

**Why distance 2+ is not 0.50 in the synthetic test.** For one adjective pair there are four
cases: good, not good, bad, not bad. Without a feature that joins the cue and the adjective,
a model that adds up scores can get at most three of the four right.

## Limits and responsible use

- SST-2 is English movie reviews. Results may not carry over to product reviews, support
  messages, sarcasm or other varieties such as Kenyan English. None of these were tested.
- The synthetic test shows what a model can represent, not how well it works on real language.
- Only `not`, `never`, `no` and `n't` count as negation. Words like "nothing" and "hardly" do not.
- The distance groups come from a word list and contain mistakes.
- The bigram model still gets 22% of negated sentences wrong. Do not use this alone to make decisions
  about people or to close complaints.

## Hardware and time

2-core x86 CPU, no GPU. Training one linear model takes under a second.

## Sources

- Jurafsky, D. and Martin, J. H. (2026). *Speech and Language Processing* (3rd ed. draft, August 2026).
- Socher, R. et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. *EMNLP*.
- Hutto, C. and Gilbert, E. (2014). VADER: a parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12.
- Data copy: github.com/clairett/pytorch-sentiment-classification.
