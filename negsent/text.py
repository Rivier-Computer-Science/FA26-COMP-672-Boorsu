"""Tokenizer and negation tagging."""
import re
from functools import lru_cache

NEGATION_CUES = frozenset({"not", "never", "no", "n't"})

# scikit-learn's default tokenizer throws away "n't", which would delete the
# very signal this project studies. This one keeps it as its own token.
_TOKEN = re.compile(r"n't|'[a-z0-9]+|[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text):
    """Lowercase, split off n't, drop punctuation.  "Don't go!" -> do n't go"""
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"\bcannot\b", "can not", text)
    text = re.sub(r"(?<=[a-z])n't\b", " n't", text)
    return _TOKEN.findall(text)


@lru_cache(maxsize=1)
def sentiment_words():
    """Sentiment words from the VADER lexicon, which was made without our data.

    Negation cues are removed, because VADER also gives "no" a score of its own.
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    lexicon = SentimentIntensityAnalyzer().lexicon
    return frozenset(w for w in lexicon if w.isalpha() and w not in NEGATION_CUES)


def negation_distance(tokens, lexicon=None):
    """Smallest gap from a negation cue to the next sentiment word after it.

    "not good" -> 1, "not very good" -> 2. None if no sentiment word follows.
    """
    lexicon = sentiment_words() if lexicon is None else lexicon
    best = None
    for i, token in enumerate(tokens):
        if token in NEGATION_CUES:
            for j in range(i + 1, len(tokens)):
                if tokens[j] in lexicon:
                    best = j - i if best is None else min(best, j - i)
                    break
    return best


def negation_info(text):
    """Describe the negation in one sentence.

    group is one of:
      none        no negation cue
      adjacent    cue directly before a sentiment word (a bigram can see both)
      farther     next sentiment word is 2 or more tokens after the cue
      no_target   there is a cue, but no lexicon sentiment word after it
    """
    tokens = tokenize(text)
    cues = sum(t in NEGATION_CUES for t in tokens)
    distance = negation_distance(tokens) if cues else None
    if not cues:
        group = "none"
    elif distance is None:
        group = "no_target"
    else:
        group = "adjacent" if distance == 1 else "farther"
    return {"n_cues": cues, "distance": distance, "group": group}
