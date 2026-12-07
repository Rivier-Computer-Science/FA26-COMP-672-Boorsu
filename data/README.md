# Data

**Stanford Sentiment Treebank, binary, full sentences (SST-2).** English movie review
sentences from Rotten Tomatoes, labelled 1 (positive) or 0 (negative). Neutral
sentences were already removed.

- Original source: Socher et al. (2013), https://nlp.stanford.edu/sentiment/
- Copy used: `data/SST2` in https://github.com/clairett/pytorch-sentiment-classification,
  at the fixed commit in `config.json`. Each file is checked against a SHA-256 hash.
- Usage: the copy has no licence file. The data is used here for study only, so the
  raw text is **not** stored in this repository. `scripts/01_prepare_data.py` downloads it.

**Splits.** These are the official train / dev / test sentences. They are full
sentences, not the phrase fragments in the GLUE version, so pieces of one sentence
cannot land on both sides. Repeated sentences are removed by the rule in
`negsent/data.py`; test is never changed. `splits/*.csv` lists every example ID used.
An ID is the split name plus the line number (from 0) in the raw file.
The files do not say which review a sentence came from, so two sentences from the
same review could still be in different splits.

**Negated subset.** A sentence with the token `not`, `never`, `no` or `n't`.

| Group | Meaning | Example |
|---|---|---|
| adjacent | cue directly before a sentiment word (distance 1) | not good |
| farther | next sentiment word is 2+ tokens after the cue | not a very good film |
| no_target | no sentiment word after the cue | did not rain |

Sentiment words come from the VADER lexicon (Hutto and Gilbert, 2014; MIT licence),
so the groups do not depend on our models. With several cues, the closest pair counts.
Punctuation is dropped first, so distance matches what a bigram sees.
This is an automatic rule, so some sentences will be in the wrong group.
