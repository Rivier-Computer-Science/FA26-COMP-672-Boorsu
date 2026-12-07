import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from negsent.logreg import LogisticRegressionGD, loss_and_gradient, sigmoid


def toy(n=300, d=8):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, d))
    y = (rng.random(n) < sigmoid(X @ rng.normal(size=d) + .3)).astype(float)
    return X, y


def test_gradient_matches_finite_differences():
    X, y = toy(40, 5)
    w, b, l2, h = np.linspace(-1, 1, 5), .2, .1, 1e-6
    _, gw, gb = loss_and_gradient(w, b, X, y, l2)
    for i in range(5):
        e = np.eye(5)[i] * h
        slope = (loss_and_gradient(w + e, b, X, y, l2)[0] - loss_and_gradient(w - e, b, X, y, l2)[0]) / (2 * h)
        assert abs(slope - gw[i]) < 1e-6
    slope = (loss_and_gradient(w, b + h, X, y, l2)[0] - loss_and_gradient(w, b - h, X, y, l2)[0]) / (2 * h)
    assert abs(slope - gb) < 1e-6


def test_matches_scikit_learn():
    X, y = toy()
    ours = LogisticRegressionGD(l2=1e-2, tol=1e-8).fit(X, y)
    theirs = LogisticRegression(C=1 / (1e-2 * len(y)), tol=1e-10, max_iter=5000).fit(X, y)
    assert ours.converged_
    assert np.allclose(ours.coef_, theirs.coef_[0], atol=1e-4)
    assert np.isclose(ours.intercept_, theirs.intercept_[0], atol=1e-4)


def test_sparse_equals_dense_and_large_scores_are_safe():
    X, y = toy()
    a = LogisticRegressionGD(l2=1e-2).fit(X, y)
    b = LogisticRegressionGD(l2=1e-2).fit(sparse.csr_matrix(X), y)
    assert np.allclose(a.coef_, b.coef_)
    assert sigmoid(np.array([-1e4, 0, 1e4])).tolist() == [0, .5, 1]
