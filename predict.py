"""Classify new sentences.

    python predict.py "The sensor is not good." "It never fails to engage us"
    python predict.py --model unigram_lr "The sensor is not good."
"""
import argparse
from pathlib import Path

import joblib

from negsent.text import negation_info, tokenize


def predict(text, bundle):
    tokens = tokenize(text)
    if not tokens:
        return {"label": "undecided", "reason": "no words in the input"}
    X = bundle["features"].transform([text])
    if X.nnz == 0:
        return {"label": "undecided", "reason": "no known words, so there is no evidence"}
    p = float(bundle["classifier"].predict_proba(X)[0])
    vocabulary = bundle["features"].tfidf.vocabulary_
    return {"label": "positive" if p >= .5 else "negative", "prob_positive": round(p, 3),
            "negation": negation_info(text)["group"], "unknown_words": [t for t in tokens if t not in vocabulary]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["bigram_lr", "unigram_lr"], default="bigram_lr")
    parser.add_argument("text", nargs="+")
    args = parser.parse_args()
    bundle = joblib.load(Path(__file__).parent / "models" / f"{args.model}.joblib")
    for text in args.text:
        print(repr(text), "->", predict(text, bundle))
