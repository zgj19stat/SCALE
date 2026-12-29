"""Lorentz distances and the Hölder mean with exponent -20."""
from math import sqrt

import numpy as np
from numba import njit


@njit(cache=True)
def hyperbolic_score(theta, edge, gradient, derivative):
    m = len(edge)
    spatial = np.empty((m, 2))
    time_coord = np.empty(m)
    distance = np.zeros(m)
    inner = np.empty((m, m))
    score = 0.
    for j in range(m):
        node = edge[j]
        x, y = theta[node, 1], theta[node, 2]
        spatial[j, 0] = x
        spatial[j, 1] = y
        time_coord[j] = sqrt(1 + x*x + y*y)
        score += theta[node, 0]
        if derivative:
            gradient[j, 0] = 1.
            gradient[j, 1] = gradient[j, 2] = 0.
    for a in range(m):
        for b in range(a + 1, m):
            value = (time_coord[a] * time_coord[b]
                     - spatial[a, 0] * spatial[b, 0] - spatial[a, 1] * spatial[b, 1])
            value = max(value, 1. + 1e-14)
            inner[a, b] = value
            d = np.arccosh(value)
            distance[a] += d
            distance[b] += d
    d_min = distance.min()
    ratio = (distance / d_min)**(-20.)
    mean = d_min * (ratio.sum() / m)**(-.05)
    if derivative:
        slope = mean * ratio / (ratio.sum() * distance)
        for a in range(m):
            for b in range(a + 1, m):
                value = inner[a, b]
                # The clipped value is constant in this branch. At the kink
                # choose the derivative from the clipped side.
                if value <= 1.+1e-14:
                    continue
                direction = -(slope[a] + slope[b]) / sqrt((value - 1.) * (value + 1.))
                for dim in range(2):
                    xa, xb = spatial[a, dim], spatial[b, dim]
                    gradient[a, dim + 1] += direction * (xa * time_coord[b] / time_coord[a] - xb)
                    gradient[b, dim + 1] += direction * (xb * time_coord[a] / time_coord[b] - xa)
    return score - mean


def positions(n, rng):
    """Appendix C of Fritz et al., mapped from the disk to the Lorentz model."""
    radius = np.arccosh(1 + rng.random(n) * (np.cosh(1.5) - 1)) / 3
    angle = rng.uniform(0, 2 * np.pi, size=n)
    radius = 2 * radius / (1 - radius**2)
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
