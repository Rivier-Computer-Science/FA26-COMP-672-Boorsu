# Analysis plan

Written before any model was run on the test set. It follows the approved proposal
and the instructor's three comments.

**Main comparison.** `unigram_lr` (baseline) against `bigram_lr`. They use the same
data, tokenizer, minimum word count, classifier and training loop. The only change
is that word pairs are added.

**Success criterion.** On the *negated* test sentences, `bigram_lr` beats the baseline
by at least 3 macro F1 points, and the 95% interval for the paired difference in
**macro F1** does not include zero. Both parts must hold. Accuracy is not used for this.

**Distance question.** Do bigrams help when the cue is directly before the sentiment
word (distance 1) and stop helping when it is farther away (distance 2 or more)?

1. *Controlled test.* Synthetic sentences with a known label rule, at distances 1 to 4.
   Expectation: bigrams solve distance 1 and fail from distance 2, because no single
   bigram contains both the cue and the sentiment word.
2. *Real test.* The macro F1 gain on the adjacent and farther groups of SST-2, each with
   its own interval, and an interval for the gap between the two gains.

The test set has only 52 adjacent sentences, so the real-data answer may be unclear.
If the interval for the gap includes zero, the report will say the real data did not
settle the question.

**Reported with every subset score.** Number of sentences, positives and negatives.

**Uncertainty.** Paired bootstrap over test sentences, 10,000 resamples, percentile
interval. It shows how much results could change with other sentences. It does not
cover retraining on other data. Neural networks also run with 5 seeds (mean and standard deviation).

**Diagnostic grid.** {unigram TF-IDF, 16-dimension SVD} x {linear, small neural network}.

**Settings.** Chosen once on the dev set by overall macro F1 (`results/tuning.json`).
No setting will be changed after seeing test results.
