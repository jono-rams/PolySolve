from importlib.metadata import PackageNotFoundError, version

from .function import Function
from .kernels_cpu import (
    _calculate_ranks_complex_numba as _calculate_ranks_complex_numba,
)
from .kernels_cpu import _calculate_ranks_numba as _calculate_ranks_numba
from .kernels_cuda import _CUPY_AVAILABLE as _CUPY_AVAILABLE
from .options import GA_Options, GAOptions
from .solvers import _get_cauchy_bound as _get_cauchy_bound

try:
    __version__ = version("polysolve")
except PackageNotFoundError:
    __version__ = "1.0.0"

__all__ = ["Function", "GA_Options", "GAOptions", "__version__"]
