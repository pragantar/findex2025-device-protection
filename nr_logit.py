"""Weighted logistic regression by Newton-Raphson, written from first principles.

    l(theta) = sum_i w_i [ y_i z_i'theta - ln(1 + exp(z_i'theta)) ]
    g        = Z'W(y - p)
    H        = -Z'WVZ,   V = diag(p(1-p))
    theta   <- theta + (Z'WVZ)^{-1} Z'W(y - p)

Standard errors: cluster-robust sandwich  C/(C-1) H^-1 (sum_c s_c s_c') H^-1.
"""
import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # numerically stable


def fit(Z, y, w, clusters=None, tol=1e-8, max_iter=100):
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    k = Z.shape[1]
    theta = np.zeros(k)
    converged = False
    for it in range(1, max_iter + 1):
        p = sigmoid(Z @ theta)
        g = Z.T @ (w * (y - p))
        info = (Z * (w * p * (1 - p))[:, None]).T @ Z
        step = np.linalg.solve(info + 1e-12 * np.eye(k), g)
        theta = theta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    p = sigmoid(Z @ theta)
    info = (Z * (w * p * (1 - p))[:, None]).T @ Z
    Hinv = np.linalg.pinv(info)
    scores = Z * (w * (y - p))[:, None]
    if clusters is None:
        meat = scores.T @ scores
        n = len(y)
        corr = n / max(n - k, 1)
        nclust = n
    else:
        cl = np.asarray(clusters)
        _, inv = np.unique(cl, return_inverse=True)
        S = np.zeros((inv.max() + 1, k))
        np.add.at(S, inv, scores)
        meat = S.T @ S
        nclust = S.shape[0]
        corr = nclust / max(nclust - 1, 1)
    V = corr * Hinv @ meat @ Hinv
    ll = float(np.sum(w * (y * (Z @ theta) - np.logaddexp(0, Z @ theta))))
    return {"theta": theta, "V": V, "converged": converged, "iterations": it,
            "loglik": ll, "n": len(y), "clusters": nclust}


def ame(Z, w, theta, V, col_on, cols_off):
    """Average marginal effect of switching indicator col_on from 0 to 1 (all cols_off set to 0),
    with a delta-method standard error."""
    Z1 = Z.copy()
    Z0 = Z.copy()
    for c in cols_off:
        Z1[:, c] = 0.0
        Z0[:, c] = 0.0
    Z1[:, col_on] = 1.0
    Z0[:, col_on] = 0.0
    p1, p0 = sigmoid(Z1 @ theta), sigmoid(Z0 @ theta)
    sw = w.sum()
    est = float(np.sum(w * (p1 - p0)) / sw)
    grad = ((Z1 * (w * p1 * (1 - p1))[:, None]).sum(0) - (Z0 * (w * p0 * (1 - p0))[:, None]).sum(0)) / sw
    se = float(np.sqrt(grad @ V @ grad))
    return est, se


def wls(Z, y, w, clusters):
    """Weighted least squares (linear probability model) with clustered SEs."""
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    ZtW = (Z * w[:, None]).T
    A = np.linalg.pinv(ZtW @ Z)
    b = A @ (ZtW @ y)
    e = y - Z @ b
    scores = Z * (w * e)[:, None]
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.zeros((inv.max() + 1, Z.shape[1]))
    np.add.at(S, inv, scores)
    C, n, k = S.shape[0], len(y), Z.shape[1]
    corr = C / (C - 1) * (n - 1) / (n - k)
    V = corr * A @ (S.T @ S) @ A
    return b, V


def dl_meta_regression(b, se, X):
    """Random-effects meta-regression with the DerSimonian-Laird (method-of-moments) tau^2."""
    b = np.asarray(b, float)
    v = np.asarray(se, float) ** 2
    X = np.asarray(X, float)
    k, p = X.shape
    W = 1.0 / v
    XtW = (X * W[:, None]).T
    A = np.linalg.inv(XtW @ X)
    d_fe = A @ (XtW @ b)
    Q = float(np.sum(W * (b - X @ d_fe) ** 2))
    P_trace = np.sum(W) - np.trace(A @ ((X * (W ** 2)[:, None]).T @ X))
    tau2 = max(0.0, (Q - (k - p)) / P_trace)
    Ws = 1.0 / (v + tau2)
    XtWs = (X * Ws[:, None]).T
    As = np.linalg.inv(XtWs @ X)
    d = As @ (XtWs @ b)
    se_d = np.sqrt(np.diag(As))
    I2 = max(0.0, (Q - (k - p)) / Q) if Q > 0 else 0.0
    return {"coef": d, "se": se_d, "tau2": tau2, "Q": Q, "df": k - p, "I2": I2, "k": k}
