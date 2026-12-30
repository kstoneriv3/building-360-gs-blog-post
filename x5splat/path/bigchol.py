"""Same Cholesky solve as scipy, done in blocks for very large systems: SciPy's threaded OpenBLAS crashed at 16,404 unknowns."""

import numpy as np
from scipy.linalg import cho_factor as _f
from scipy.linalg import cho_solve as _s
from scipy.linalg import solve_triangular as _t

LIMIT, B = 12000, 3000


def cho_factor(A, overwrite_a=False, **kw):
    n = len(A)
    if n <= LIMIT:
        return _f(A, overwrite_a=overwrite_a, **kw)
    A = A if overwrite_a else A.copy()
    for a in range(0, n, B):  # lower triangle, right-looking
        b = min(a + B, n)
        A[a:b, a:b] = np.tril(_f(A[a:b, a:b], lower=True, check_finite=False)[0])
        if b == n:
            break
        A[b:, a:b] = _t(A[a:b, a:b], A[b:, a:b].T, lower=True, check_finite=False).T
        for c in range(b, n, B):
            d = min(c + B, n)
            A[c:, c:d] -= A[c:, a:b] @ A[c:d, a:b].T
    return A, "blocks"


def cho_solve(F, g, **kw):
    A, k = F
    if not isinstance(k, str):
        return _s(F, g, **kw)
    n = len(A)
    x = np.array(g, float)
    e = list(range(0, n, B))
    for a in e:
        b = min(a + B, n)
        x[a:b] = _t(A[a:b, a:b], x[a:b] - A[a:b, :a] @ x[:a], lower=True, check_finite=False)
    for a in e[::-1]:
        b = min(a + B, n)
        x[a:b] = _t(A[a:b, a:b], x[a:b] - A[b:, a:b].T @ x[b:], lower=True, trans=1, check_finite=False)
    return x
