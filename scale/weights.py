"""Conditional weights for the two-part occurrence model."""
from math import log

import numpy as np
from numba import njit
from scipy.optimize import minimize

from scale.sampling import CenteringBasis


def generate_weights(edges, alpha_w, rng):
    rate = np.exp(.5 + alpha_w[edges].mean(axis=1))
    weights = rng.poisson(rate)
    while (missing := weights == 0).any():
        weights[missing] = rng.poisson(rate[missing])
    return weights


@njit(cache=True)
def weight_loss(alpha_w, beta, edges, weights, grad):
    loss, slope = 0., 0.
    m = edges.shape[1]
    for edge, y in zip(edges, weights):
        x = beta
        for i in edge:
            x += alpha_w[i] / m
        rate = np.exp(x)
        loss += rate + np.log(-np.expm1(-rate)) - y*x
        residual = rate / -np.expm1(-rate) - y
        slope += residual
        for i in edge:
            grad[i] += residual / m
    return loss, slope


def fit_weights(n, observed, weights):
    basis = CenteringBasis(n)
    orders = tuple(observed)
    total = sum(map(len, weights.values()))
    start = np.r_[np.zeros(n - 1), np.full(len(orders), log(1.5))]

    def objective(x):
        alpha = basis.forward(x[:n-1, None]).ravel()
        grad = np.zeros(n)
        beta_grad = np.zeros(len(orders))
        loss = 0.
        for j, m in enumerate(orders):
            value, beta_grad[j] = weight_loss(alpha, x[n-1+j], observed[m], weights[m], grad)
            loss += value
        return loss / total, np.r_[basis.adjoint(grad[:, None]).ravel(), beta_grad] / total

    fit = minimize(objective, start, jac=True, bounds=[(-6., 6.)] * len(start),
                   method="L-BFGS-B", options=dict(ftol=1e-10, gtol=3e-6, maxiter=520))
    diagnostic=dict(converged=bool(fit.success),message=str(fit.message),iterations=int(fit.nit),
                    evaluations=int(fit.nfev),objective=float(fit.fun))
    return basis.forward(fit.x[:n-1, None]).ravel(), dict(zip(orders, fit.x[n-1:])), diagnostic
