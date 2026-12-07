"""Logistic regression written from scratch (loss, gradient, training loop)."""
import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z)))    # no overflow for large |z|


def loss_and_gradient(w, b, X, y, l2):
    """Mean cross-entropy plus (l2/2)*||w||^2. The bias b is not penalised.

    For one example the loss is log(1 + e^z) - y*z, with z = w.x + b.
    Its slope with respect to z is simply (predicted probability - label).
    """
    z = X @ w + b
    loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * (w @ w)
    error = sigmoid(z) - y
    return loss, X.T @ error / len(y) + l2 * w, error.mean()


class LogisticRegressionGD:
    """Full-batch gradient descent with Nesterov momentum.

    Works on dense arrays and SciPy sparse matrices. The weights start at zero and
    every step uses all the data, so there is no randomness in training.
    """

    def __init__(self, l2=1e-4, max_iter=5000, tol=1e-5):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol

    def _safe_step(self, X):
        """1/L, where L bounds the curvature. Steps this size cannot blow up."""
        n, d = X.shape
        v, u = np.ones(d) / np.sqrt(d + 1), 1 / np.sqrt(d + 1)
        for _ in range(100):                       # power iteration, bias included
            p = X @ v + u
            v, u = X.T @ p / n, p.mean()
            size = np.sqrt(v @ v + u * u)
            v, u = v / size, u / size
        return 1.0 / (0.25 * size * 1.05 + self.l2)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        step = self._safe_step(X)
        w, b = np.zeros(X.shape[1]), 0.0
        w_old, b_old, t = w, b, 1.0
        self.loss_history_ = []
        self.converged_ = False
        for self.n_iter_ in range(1, self.max_iter + 1):
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            m = (t - 1) / t_new
            w_look, b_look = w + m * (w - w_old), b + m * (b - b_old)
            loss, gw, gb = loss_and_gradient(w_look, b_look, X, y, self.l2)
            self.loss_history_.append(float(loss))
            w_old, b_old = w, b
            w, b = w_look - step * gw, b_look - step * gb
            # Momentum is pushing uphill: forget it and start building it again
            t = 1.0 if gw @ (w - w_old) + gb * (b - b_old) > 0 else t_new
            if np.sqrt(gw @ gw + gb * gb) < self.tol:
                self.converged_ = True
                break
        self.coef_, self.intercept_ = w, float(b)
        return self

    def decision_function(self, X):
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        """Probability of the positive class, shape (N,)."""
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
