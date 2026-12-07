"""The five systems: features (TF-IDF or SVD) plus a linear or neural classifier."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

from .logreg import LogisticRegressionGD
from .text import tokenize

# name: (features, classifier)
SYSTEMS = {
    "unigram_lr": ("unigram", "linear"),      # baseline
    "bigram_lr": ("bigram", "linear"),        # the proposed change
    "unigram_mlp": ("unigram", "mlp"),        # diagnostic grid
    "svd_lr": ("svd", "linear"),
    "svd_mlp": ("svd", "mlp"),
}


class Features:
    """Fitted on training text only. The bigram version keeps every unigram."""

    def __init__(self, kind, min_df=1, svd_dim=16, seed=17):
        self.kind = kind
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                     ngram_range=(1, 2 if kind == "bigram" else 1), min_df=min_df)
        self.svd = TruncatedSVD(svd_dim, random_state=seed) if kind == "svd" else None

    def fit_transform(self, texts):
        X = self.tfidf.fit_transform(texts)
        return self.svd.fit_transform(X) if self.svd else X

    def transform(self, texts):
        X = self.tfidf.transform(texts)
        return self.svd.transform(X) if self.svd else X


class SmallMLP:
    """scikit-learn's one-hidden-layer network, trained for a set number of epochs."""

    def __init__(self, hidden=16, epochs=10, seed=0):
        self.epochs = epochs
        self.net = MLPClassifier((hidden,), learning_rate_init=1e-3, batch_size=64, random_state=seed)

    def fit(self, X, y, after_epoch=None):
        for epoch in range(1, self.epochs + 1):
            self.net.partial_fit(X, y, classes=[0, 1])
            if after_epoch:
                after_epoch(epoch, self)
        return self

    def predict_proba(self, X):
        return self.net.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def make_classifier(kind, params, seed=0):
    if kind == "linear":
        return LogisticRegressionGD(l2=params["l2"])
    return SmallMLP(params["hidden"], params["epochs"], seed)


def labels(rows):
    return np.array([r["label"] for r in rows])


def texts(rows):
    return [r["text"] for r in rows]
