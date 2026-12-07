# Failure analysis

Exploratory: done after the test results were known. No setting was changed because of it.
Numbers come from `results/failure_analysis.json`. Every negated test sentence is in
`results/negated_cases.csv` with its outcome and its strongest features.

## Why did the gain not come from adjacent negation?

In the synthetic test, bigrams solved "not good" perfectly. In real reviews they did not
help the adjacent group at all. Three facts explain most of this.

1. **The right pair is often missing.** Only 20 of the 52 adjacent test sentences contain
   a cue + sentiment word pair that the model kept from training. For "n't good" or
   "never boring" it has no feature. The synthetic corpus repeats the same few pairs
   many times, so it never has this problem.
2. **The pairs it has are weak.** "not bad" gets +0.22, but "bad" alone gets -3.79, so
   the pair cannot turn the sentence around.
3. **Most of the gain is not about negation.** We retrained with one kind of bigram at a time.

| Features | Bigrams added | Macro F1, negated | Gain | 95% interval |
|---|---|---|---|---|
| unigrams only (same scaling) | 0 | 0.691 | | |
| + cue directly before a sentiment word | 40 | 0.689 | -0.001 | [-0.012, +0.008] |
| + all bigrams with a cue | 295 | 0.706 | +0.015 | [-0.006, +0.036] |
| + bigrams without a cue | 11,819 | 0.732 | +0.042 | [+0.010, +0.074] |
| + all bigrams | 12,114 | 0.756 | +0.065 | [+0.033, +0.100] |

The first row is slightly below the real baseline (0.695), because it keeps the TF-IDF
scaling of the bigram model so the rows can be compared.

Cue bigrams that did learn something useful are often fixed phrases, not flipped
sentiment words: "not too" (+1.34), "may not" (+1.23) and "not only" (+0.72) lean
positive, while "not very" (-1.12) and "not a" (-1.02) lean negative.

## Examples

P is the predicted chance of "positive", baseline -> bigram model.

| ID | True | Group | P | Outcome | What happened |
|---|---|---|---|---|---|
| test-1336 "frenetic but not really funny" | neg | farther (2) | 0.53 -> 0.49 | fixed | "not really" and "but not" lean negative. No pair joins "not" and "funny". |
| test-1035 "narc may not get an 'a' ..." | pos | farther (13) | 0.48 -> 0.51 | fixed | "may not" usually starts a concession, so it leans positive. |
| test-0399 "... comic moments never click" | neg | no target | 0.56 -> 0.47 | fixed | The help came from "but the", which has no negation cue in it. |
| test-1492 "do n't waste your money" | neg | adjacent | 0.09 -> 0.10 | both right | Right without flipping anything: "n't" and "waste" are both negative words. |
| test-0880 "... they 're not exactly flattering" | neg | farther (2) | 0.42 -> 0.52 | broken | "and they" happened to have a positive weight. |
| test-0412 "not a bad journey at all" | pos | farther (2) | 0.12 -> 0.08 | both wrong | "bad", "not", "not a" and "a bad" are all negative, so they add up. |
| test-0458 "it never fails to engage us" | pos | adjacent | 0.34 -> 0.37 | both wrong | "never fails" is +0.61, but "fails" and "fails to" outweigh it. |
| test-1820 "... it is n't funny , either" | neg | adjacent | 0.58 -> 0.52 | both wrong | "funny" still wins over "n't" and "is n't". |
| test-1187 "is n't it great ?" | pos | farther (2) | 0.34 -> 0.18 | both wrong | A rhetorical question is not real negation, and bigrams made it worse. |

## Types of error

- **Negated negative words** ("not a bad", "never fails", "does n't suck"). Both models
  add up the negative scores instead of flipping them.
- **Cue too far from its target.** 35 farther sentences are wrong in both models.
- **Two or more cues.** These 30 sentences have a 33% error rate in both models. With one
  cue, the rate falls from 27% to 21% when bigrams are added.
- **Not really negation** ("no matter how", "is n't it great?", "ca n't help but").

Many fixed cases moved only a little around 0.5. The bigram model is slightly
better at close calls. It has not learned a rule for negation.

## Limits of the distance groups

The groups come from a word list, so some are wrong. VADER counts "want" and "like" as
sentiment words, so "wo n't want to miss" is tagged as adjacent even though "miss" matters more.
