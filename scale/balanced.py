"""L-BFGS-B with every intercept measured in units of the square root of its count.

The solution is returned in the original coordinates, and the stopping rule checks the projected gradient in these
coordinates at every accepted iterate. Only the search uses the scaled coordinates.
"""

from math import sqrt
import numpy as np
from scipy.optimize import minimize, OptimizeResult


def units(n, orders, expected):
    # Intercept curvature is proportional to a layer count, and vertex
    # curvature to the mean number of incidences over its fitted layers.
    def size(key):
        return sum(key) if isinstance(key, tuple) else int(key)

    degree = sum(expected[key] * size(key) for key in orders) / n
    if degree <= 0.0 or n < 2:
        raise ValueError('Invalid exposure')
    return np.array([sqrt(max(1.0, expected[key] / degree)) for key in orders])


def transform(x0, bounds, scales):
    x0 = np.asarray(x0, dtype=np.float64)
    physical = np.array(bounds, dtype=np.float64)
    if (
        x0.ndim != 1
        or physical.shape != (len(x0), 2)
        or not 0 < len(scales) < len(x0)
        or not np.isfinite(physical).all()
        or not np.isfinite(scales).all()
        or np.any(np.asarray(scales) < 1.0)
        or (physical[:, 0] > physical[:, 1]).any()
    ):
        raise ValueError('Invalid change of coordinates')
    scale = np.ones_like(x0)
    scale[-len(scales) :] = scales
    b = physical * scale[:, None]

    def decode(z):
        x = np.clip(z / scale, physical[:, 0], physical[:, 1])
        # Resolve endpoint roundoff in the order intercepts from scaled bounds.
        for i in range(len(x) - len(scales), len(x)):
            if z[i] <= b[i, 0]:
                x[i] = physical[i, 0]
            elif z[i] >= b[i, 1]:
                x[i] = physical[i, 1]
        return x

    def convert(g):
        return g / scale

    def projected(x, g):
        return float(np.abs(np.clip(g, x - physical[:, 1], x - physical[:, 0])).max())

    return x0 * scale, b, decode, convert, projected


def solve(fun, x0, bounds, options, scales, callback=None):
    start, b, decode, convert, projected = transform(x0, bounds, scales)
    latest = None
    hit = None
    accepted = 0
    gtol = options['gtol']

    def scaled(z):
        nonlocal latest
        x = decode(z)
        value, grad = fun(x)
        latest = (z.copy(), x, grad)
        return value, convert(grad)

    def step(intermediate_result):
        nonlocal hit, accepted
        accepted += 1
        z, x, g = latest
        if not np.array_equal(z, intermediate_result.x):
            raise RuntimeError('Gradient not matched to the accepted iterate')
        if callback is not None:
            callback(intermediate_result=OptimizeResult(x=x, fun=intermediate_result.fun))
        if accepted < options['maxiter'] and projected(x, g) <= gtol:
            hit = z.copy()
            raise StopIteration

    start = np.clip(start, b[:, 0], b[:, 1])
    initial = scaled(start)
    if projected(latest[1], latest[2]) <= gtol:
        return OptimizeResult(
            status=0,
            success=True,
            message='CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL',
            x=latest[1],
            jac=latest[2],
            fun=initial[0],
            nit=0,
            nfev=1,
            physical_pg=projected(latest[1], latest[2]),
        )

    def cached(z):
        nonlocal initial
        if initial is not None:
            if not np.array_equal(z, start):
                raise RuntimeError('Solver started from an unexpected point')
            value = initial
            initial = None
            return value
        return scaled(z)

    result = minimize(
        cached, start, bounds=b, jac=True, method='L-BFGS-B', callback=step, options=dict(options, gtol=0.0)
    )
    if hit is not None:
        if not (result.status == 99 and np.array_equal(hit, result.x)):
            raise RuntimeError('Solver did not stop at the physical gradient test')
        result.update(status=0, success=True, message='CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL')
    z = result.x
    result.x = decode(z)
    if np.array_equal(latest[0], z):
        result.jac = latest[2]
    else:
        # A failed line search may restore an earlier point.
        result.jac = result.jac.copy()
        result.jac[-len(scales) :] *= scales
    result.pop('hess_inv', None)
    result.physical_pg = projected(result.x, result.jac)
    return result
