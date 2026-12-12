"""Reference numerics: the arithmetic R performs, reproduced operation for operation.

Not an API. These helpers exist so that the functional layer ported from R
(spectral shift, warm-start projection) reproduces R's bits where the algorithm
is deterministic, instead of inheriting numpy's summation and BLAS choices.

  * R's ``sum()`` accumulates sequentially in ``long double`` (src/main/summary.c,
    ``rsum``) and casts once. numpy's ``sum`` is pairwise, so it is not usable.
  * R's ``A %*% v`` for a vector ``v`` calls BLAS ``dgemv('N')``. Netlib's loop is
    a column-wise axpy (``y_i += x_j * a_ij``, j outer), with no FMA. numpy's ``@``
    calls its own bundled OpenBLAS, which orders and fuses differently.
  * R's ``crossprod(v, w)`` for two vectors is ``dgemv('T')`` on an N x 1 matrix:
    a sequential double dot product.

SCOPE. This matches R **linked to netlib reference BLAS** (the fixtures record
``blas_is_reference_netlib``). With OpenBLAS/MKL/Accelerate in R the matvec half
does not carry over. ``long double`` is x87 80-bit only where ``numpy.longdouble``
has a 64-bit significand (x86-64 Linux/macOS-x86); elsewhere ``rsum`` falls back
to a sequential float64 sum and bit parity with an x87 R is not available.
"""
from __future__ import annotations

import numpy as np

#: True when numpy.longdouble is the x87 extended type R's ``sum()`` uses.
LONGDOUBLE_IS_X87 = np.finfo(np.longdouble).nmant == 63


def rsum(x) -> float:
    """R's ``sum(x)`` for a double vector: sequential ``long double`` accumulation."""
    x = np.ascontiguousarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    if LONGDOUBLE_IS_X87:
        return float(np.add.accumulate(x.astype(np.longdouble))[-1])
    return float(np.add.accumulate(x)[-1])


def matvec_ref(A: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``A %*% v`` as netlib ``dgemv('N')`` computes it (column-wise axpy, no FMA)."""
    y = np.zeros(A.shape[0], dtype=np.float64)
    for j in range(A.shape[1]):
        y += v[j] * A[:, j]
    return y


def dot_ref(v: np.ndarray, w: np.ndarray) -> float:
    """``crossprod(v, w)`` for vectors: netlib ``dgemv('T')``, a sequential double sum."""
    return float(np.add.accumulate(v * w)[-1])
