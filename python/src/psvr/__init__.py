"""psvr -- Phase 1: binding to the portable C++ core. No estimator yet."""
from importlib import metadata as _metadata

from ._core import (  # noqa: F401
    build_info,
    fp_contraction_is_off,
    kernel_linear,
    kernel_poly,
    kernel_rbf,
    smo_fit,
)

try:
    __version__ = _metadata.version("psvr")
except _metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0.dev0"

__all__ = [
    "build_info", "fp_contraction_is_off",
    "kernel_linear", "kernel_poly", "kernel_rbf", "smo_fit",
]
