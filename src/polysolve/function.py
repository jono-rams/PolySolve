import cmath
import copy
import math
import sys
import warnings
from collections.abc import Sequence
from typing import Any, Optional, Union

try:
    from typing import TypeGuard
except ImportError:  # pragma: no cover
    from typing_extensions import TypeGuard

import numpy as np
from numpy.polynomial import Polynomial

from .kernels_cuda import _CUPY_AVAILABLE
from .options import GA_Options
from .solvers import (
    solve_complex_cuda,
    solve_complex_numpy,
    solve_x_cuda,
    solve_x_numpy,
)

Scalar = Union[int, float, complex, np.number]
CoeffInput = Union[Sequence[Scalar], np.ndarray]


def _is_scalar(obj: object) -> TypeGuard[Scalar]:
    """Returns True if obj is a numeric scalar (excluding bool / np.bool_)."""
    return isinstance(obj, (int, float, complex, np.number)) and not isinstance(
        obj, (bool, np.bool_)
    )


def _is_coeff_container(obj: object) -> TypeGuard[CoeffInput]:
    """Returns True if obj is a sequence (not str/bytes) or numpy ndarray."""
    return isinstance(obj, np.ndarray) or (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes, bytearray))
    )


def _format_real(val: float) -> str:
    """Formats a real float without unnecessary trailing '.0'."""
    if val == 0.0:
        return "0"
    if math.isfinite(val) and val.is_integer():
        return str(int(val))
    return str(val)


def _format_complex_term(c: complex) -> str:
    """Formats a non-real complex coefficient in parenthesized form."""
    r = 0.0 if c.real == 0.0 else float(c.real)
    im = 0.0 if c.imag == 0.0 else float(c.imag)
    if r == 0.0:
        return f"({_format_real(im)}j)"
    sign = "+" if im >= 0.0 else "-"
    return f"({_format_real(r)}{sign}{_format_real(abs(im))}j)"


def _is_cupy_available() -> bool:
    """Returns whether CuPy is available, respecting package-level overrides."""
    pkg = sys.modules.get(__package__ or "polysolve")
    if pkg is not None and hasattr(pkg, "_CUPY_AVAILABLE"):
        return bool(pkg._CUPY_AVAILABLE)
    return _CUPY_AVAILABLE


def _validate_and_extract_coeffs(coefficients: CoeffInput) -> list[Any]:
    """Validates a coefficient container and returns a flat list of numeric scalars."""
    if not _is_coeff_container(coefficients):
        raise TypeError(
            "Coefficients must be a sequence or 1D numpy array, "
            f"but got {type(coefficients).__name__}."
        )
    if isinstance(coefficients, np.ndarray) and coefficients.ndim != 1:
        raise ValueError(
            f"Coefficients array must be 1-dimensional, but got {coefficients.ndim}D."
        )

    coeffs_list = list(coefficients)
    if len(coeffs_list) == 0:
        raise ValueError("Coefficients sequence cannot be empty.")

    for coeff in coeffs_list:
        if not _is_scalar(coeff):
            raise ValueError(
                f"All coefficients must be numeric scalars (not bool), but got {coeff!r}."
            )

    return coeffs_list


class Function:
    """
    Represents a polynomial function of the form:
    c_0*x^n + c_1*x^(n-1) + ... + c_n
    """

    def __init__(
        self,
        largest_exponent: Union[int, Sequence[Scalar], np.ndarray],
        coefficients: Optional[Union[Sequence[Scalar], np.ndarray]] = None,
    ) -> None:
        """
        Initializes a polynomial function either by degree or directly from
        coefficients in descending power order.

        Args:
            largest_exponent: Either a non-negative integer degree (n), or a
                sequence / 1D numpy array of coefficients in descending power order.
            coefficients: Optional sequence or 1D numpy array of coefficients
                in descending power order (only valid when first argument is an int).

        Raises:
            TypeError: If the first argument has an invalid type.
            ValueError: If arguments are inconsistent, boolean, negative, empty,
                non-1D, or have invalid coefficients.
        """
        self._largest_exponent: int = 0
        self._coefficients: Optional[np.ndarray] = None
        self.poly_obj: Optional[Polynomial] = None
        self._initialized: bool = False

        if _is_coeff_container(largest_exponent):
            if coefficients is not None:
                raise ValueError(
                    "Cannot pass 'coefficients' when the first argument is "
                    "already a coefficient sequence."
                )
            raw_coeffs = _validate_and_extract_coeffs(largest_exponent)
            trimmed = self._strip_leading_zeros(raw_coeffs)
            self._largest_exponent = len(trimmed) - 1
            self.set_coeffs(trimmed)
            return

        if isinstance(largest_exponent, bool):
            raise ValueError(
                f"largest_exponent must be a non-negative integer, but got {largest_exponent!r}."
            )

        if not isinstance(largest_exponent, int):
            raise TypeError(
                "largest_exponent must be a non-negative int or a coefficient "
                f"sequence, but got {type(largest_exponent).__name__}."
            )

        if largest_exponent < 0:
            raise ValueError(
                f"largest_exponent must be >= 0, but got {largest_exponent}."
            )

        self._largest_exponent = largest_exponent

        if coefficients is not None:
            self.set_coeffs(coefficients)

    @classmethod
    def from_coefficients(
        cls, coefficients: Union[Sequence[Scalar], np.ndarray]
    ) -> "Function":
        """
        Constructs a Function directly from descending-order coefficients.

        Args:
            coefficients: A non-empty sequence or 1D numpy array of coefficients
                in descending power order.

        Returns:
            Function: A new initialized Function instance.
        """
        if not _is_coeff_container(coefficients):
            raise TypeError(
                "coefficients must be a sequence or 1D numpy array, "
                f"but got {type(coefficients).__name__}."
            )
        return cls(coefficients)

    @staticmethod
    def _strip_leading_zeros(
        coeffs: Union[np.ndarray, Sequence[Any]],
    ) -> Union[np.ndarray, list[Any]]:
        """Removes only exact leading zero coefficients, preserving [0]."""
        if isinstance(coeffs, np.ndarray):
            idx = 0
            last = len(coeffs) - 1
            while idx < last and coeffs[idx] == 0:
                idx += 1
            return coeffs[idx:]

        idx = 0
        last = len(coeffs) - 1
        while idx < last and coeffs[idx] == 0:
            idx += 1
        return list(coeffs[idx:])

    def _set_from_array(self, coeffs: np.ndarray) -> None:
        """Stores a read-only copy of descending coeffs and syncs poly_obj."""
        is_complex = bool(np.issubdtype(coeffs.dtype, np.complexfloating))
        target_dtype = np.complex128 if is_complex else np.float64

        arr = np.array(coeffs, dtype=target_dtype, copy=True)
        arr.flags.writeable = False

        self._coefficients = arr
        self.poly_obj = Polynomial(arr[::-1].copy())
        self._largest_exponent = len(arr) - 1
        self._initialized = True

    def set_coeffs(self, coefficients: Union[Sequence[Scalar], np.ndarray]) -> None:
        """
        Sets the coefficients of the polynomial.

        Args:
            coefficients: A sequence or 1D numpy array of integer, float, or
                complex coefficients in descending power order. Length must be
                largest_exponent + 1.

        Raises:
            TypeError: If coefficients is not a sequence or ndarray.
            ValueError: If the coefficients are invalid, empty, non-1D, wrong
                length, or have a zero leading coefficient for degree > 0.
        """
        coeffs_list = _validate_and_extract_coeffs(coefficients)

        expected_size = self._largest_exponent + 1
        if len(coeffs_list) != expected_size:
            raise ValueError(
                f"Function with exponent {self._largest_exponent} requires "
                f"{expected_size} coefficients, but {len(coeffs_list)} were given."
            )
        if coeffs_list[0] == 0 and self._largest_exponent > 0:
            raise ValueError(
                "The first constant (for the largest exponent) cannot be 0."
            )

        is_complex = any(
            isinstance(c, (complex, np.complexfloating)) for c in coeffs_list
        )
        target_dtype = np.complex128 if is_complex else np.float64

        arr = np.array(coeffs_list, dtype=target_dtype)
        arr.flags.writeable = False

        self._coefficients = arr
        self.poly_obj = Polynomial(arr[::-1].copy())
        self._largest_exponent = len(arr) - 1
        self._initialized = True

    def _require_initialized(self) -> tuple[np.ndarray, Polynomial]:
        """Raises RuntimeError if uninitialized; returns (coefficients, poly_obj)."""
        if not self._initialized or self._coefficients is None or self.poly_obj is None:
            raise RuntimeError(
                "Function is not fully initialized. Call .set_coeffs() first."
            )
        return self._coefficients, self.poly_obj

    def _check_initialized(self) -> None:
        """Raises a RuntimeError if the function coefficients have not been set."""
        self._require_initialized()

    @property
    def coefficients(self) -> Optional[np.ndarray]:
        """Returns the polynomial coefficients in descending power order (read-only)."""
        return self._coefficients

    @property
    def largest_exponent(self) -> int:
        """Returns the largest exponent of the function."""
        return self._largest_exponent

    @property
    def degree(self) -> int:
        """Returns the largest exponent of the function."""
        return self._largest_exponent

    def solve_y(
        self, x_val: Union[int, float, complex, np.ndarray]
    ) -> Union[float, complex, np.ndarray]:
        """
        Solves for y given an x value (evaluates the polynomial at x).

        Args:
            x_val: The x-value (or array of x-values) to evaluate.

        Returns:
            The resulting y-value (or array of y-values).
        """
        _, poly_obj = self._require_initialized()
        return poly_obj(x_val)

    def __call__(
        self, x_val: Union[int, float, complex, np.ndarray]
    ) -> Union[float, complex, np.ndarray]:
        """Allows calling the Function instance directly as f(x)."""
        return self.solve_y(x_val)

    def derivative(self) -> "Function":
        """
        Calculates the first derivative of the function.

        Returns:
            Function: A new Function object representing the derivative.
        """
        _, poly_obj = self._require_initialized()
        if self._largest_exponent == 0:
            return Function(0, [0])

        deriv_poly = poly_obj.deriv(1)
        return Function.from_coefficients(deriv_poly.coef[::-1])

    def nth_derivative(self, n: int) -> "Function":
        """
        Calculates the nth derivative of the function.

        Args:
            n: The order of the derivative to calculate (positive integer).

        Returns:
            Function: A new Function object representing the nth derivative.
        """
        _, poly_obj = self._require_initialized()

        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("Derivative order 'n' must be a positive integer.")

        if n > self._largest_exponent:
            return Function(0, [0])

        deriv_poly = poly_obj.deriv(n)
        return Function.from_coefficients(deriv_poly.coef[::-1])

    def integral(
        self, constant_of_integration: Union[int, float, complex] = 0.0
    ) -> "Function":
        """
        Calculates the indefinite integral (antiderivative).

        Args:
            constant_of_integration: The constant term C added after integration.

        Returns:
            Function: A new Function object representing the antiderivative.
        """
        _, base_poly = self._require_initialized()
        if not _is_scalar(constant_of_integration):
            raise ValueError(
                "constant_of_integration must be a numeric scalar, "
                f"but got {constant_of_integration!r}."
            )

        if isinstance(
            constant_of_integration, (complex, np.complexfloating)
        ) and not np.issubdtype(base_poly.coef.dtype, np.complexfloating):
            base_poly = Polynomial(base_poly.coef.astype(np.complex128))
        integ_poly = base_poly.integ(m=1, k=[constant_of_integration])
        return Function.from_coefficients(integ_poly.coef[::-1])

    def get_real_roots(
        self, options: Optional[GA_Options] = None, use_cuda: bool = False
    ) -> np.ndarray:
        """
        Uses a genetic algorithm to find approximate real roots (where y=0).

        Args:
            options: Configuration for the genetic algorithm.
            use_cuda: If True, attempts to use CUDA for acceleration.

        Returns:
            np.ndarray: An array of approximate real root values.
        """
        self._check_initialized()
        if options is None:
            options = GA_Options()
        safe_options = copy.copy(options)
        safe_options.find_complex = False
        return self.solve_x(0.0, safe_options, use_cuda)

    def get_roots(
        self, options: Optional[GA_Options] = None, use_cuda: bool = False
    ) -> np.ndarray:
        """
        Uses a genetic algorithm to find approximate roots (where y=0).

        Args:
            options: Configuration for the genetic algorithm.
            use_cuda: If True, attempts to use CUDA for acceleration.

        Returns:
            np.ndarray: An array of approximate root values.
        """
        self._check_initialized()
        if options is None:
            options = GA_Options()
        return self.solve_x(0.0, options, use_cuda)

    def solve_x(
        self,
        y_val: Union[float, complex],
        options: Optional[GA_Options] = None,
        use_cuda: bool = False,
    ) -> np.ndarray:
        """
        Uses a genetic algorithm to find x-values for a given y-value.

        Args:
            y_val: The target y-value.
            options: Configuration for the genetic algorithm.
            use_cuda: If True, attempts to use CUDA for acceleration.

        Returns:
            np.ndarray: An array of approximate x-values.

        Raises:
            ValueError: If the polynomial is constant and equals y_val everywhere.
        """
        coeffs, _ = self._require_initialized()
        if options is None:
            options = GA_Options()

        if options.find_complex:
            target_y: Union[float, complex] = complex(y_val)
        else:
            if isinstance(y_val, (complex, np.complexfloating)):
                if y_val.imag != 0:
                    warnings.warn(
                        "Complex y_val passed but options.find_complex is False. "
                        "The imaginary part of y_val will be ignored.",
                        UserWarning,
                        stacklevel=2,
                    )
                target_y = float(y_val.real)
            else:
                target_y = float(y_val)

        if self._largest_exponent == 0:
            if np.isclose(coeffs[0], target_y, rtol=1e-12, atol=1e-15):
                raise ValueError(
                    "Constant polynomial equals target y_val everywhere "
                    "(infinitely many solutions)."
                )
            return np.array(
                [], dtype=np.complex128 if options.find_complex else np.float64
            )

        cupy_available = _is_cupy_available()

        if options.find_complex:
            if use_cuda and cupy_available:
                return self._solve_complex_cuda(complex(target_y), options)
            if use_cuda:
                warnings.warn(
                    "use_cuda=True was specified, but CuPy is not installed. "
                    "Falling back to NumPy (CPU) for complex roots.",
                    UserWarning,
                )
            return self._solve_complex_numpy(complex(target_y), options)

        if use_cuda and cupy_available:
            return self._solve_x_cuda(float(target_y.real), options)
        if use_cuda:
            warnings.warn(
                "use_cuda=True was specified, but CuPy is not installed. "
                "Falling back to NumPy (CPU). For GPU acceleration, "
                "install with 'pip install polysolve[cuda12]'.",
                UserWarning,
            )

        return self._solve_x_numpy(float(target_y.real), options)

    def _solve_x_numpy(self, y_val: float, options: GA_Options) -> np.ndarray:
        """Genetic algorithm implementation using NumPy (CPU)."""
        coeffs, _ = self._require_initialized()
        return solve_x_numpy(coeffs, y_val, options)

    def _solve_complex_numpy(self, y_val: complex, options: GA_Options) -> np.ndarray:
        """Complex-plane genetic algorithm implementation using NumPy (CPU)."""
        coeffs, _ = self._require_initialized()
        return solve_complex_numpy(coeffs, y_val, options)

    def _solve_x_cuda(self, y_val: float, options: GA_Options) -> np.ndarray:
        """Genetic algorithm implementation using CuPy (GPU/CUDA)."""
        coeffs, _ = self._require_initialized()
        return solve_x_cuda(coeffs, y_val, options)

    def _solve_complex_cuda(self, y_val: complex, options: GA_Options) -> np.ndarray:
        """Complex-plane genetic algorithm implementation using CuPy (GPU/CUDA)."""
        coeffs, _ = self._require_initialized()
        return solve_complex_cuda(coeffs, y_val, options)

    def __str__(self) -> str:
        """Returns a human-readable descending-power string representation."""
        if not self._initialized or self._coefficients is None:
            return "Uninitialized Function"

        degree = self._largest_exponent
        terms: list[str] = []

        for idx, raw_coeff in enumerate(self._coefficients):
            power = degree - idx
            if raw_coeff == 0:
                continue

            is_non_real = (
                isinstance(raw_coeff, (complex, np.complexfloating))
                and raw_coeff.imag != 0
            )

            if power == 0:
                var_part = ""
            elif power == 1:
                var_part = "x"
            else:
                var_part = f"x^{power}"

            if is_non_real:
                coeff_str = _format_complex_term(complex(raw_coeff))
                if not terms:
                    terms.append(f"{coeff_str}{var_part}")
                else:
                    terms.append(f" + {coeff_str}{var_part}")
            else:
                val = float(raw_coeff.real)
                if val == 0.0:
                    continue
                is_neg = val < 0.0
                abs_val = abs(val)

                if power >= 1 and abs_val == 1.0:
                    mag_str = ""
                else:
                    mag_str = _format_real(abs_val)

                if not terms:
                    sign_prefix = "-" if is_neg else ""
                    terms.append(f"{sign_prefix}{mag_str}{var_part}")
                else:
                    join = " - " if is_neg else " + "
                    terms.append(f"{join}{mag_str}{var_part}")

        return "".join(terms) if terms else "0"

    def __repr__(self) -> str:
        """Returns a reconstructible string representation of the function."""
        if not self._initialized or self._coefficients is None:
            return f"Function({self._largest_exponent})"
        return f"Function({self._largest_exponent}, {self._coefficients.tolist()})"

    def __add__(self, other: Union["Function", Scalar]) -> "Function":
        """Adds another Function or a scalar constant to this function."""
        if isinstance(other, Function):
            _, p1 = self._require_initialized()
            _, p2 = other._require_initialized()
            new_poly = p1 + p2
            return Function.from_coefficients(new_poly.coef[::-1])
        if _is_scalar(other):
            _, p1 = self._require_initialized()
            new_poly = p1 + other
            return Function.from_coefficients(new_poly.coef[::-1])
        return NotImplemented

    def __radd__(self, other: Scalar) -> "Function":
        """Handles scalar addition from the right (e.g., 5 + func)."""
        if _is_scalar(other):
            return self.__add__(other)
        return NotImplemented

    def __sub__(self, other: Union["Function", Scalar]) -> "Function":
        """Subtracts another Function or a scalar constant from this function."""
        if isinstance(other, Function):
            _, p1 = self._require_initialized()
            _, p2 = other._require_initialized()
            new_poly = p1 - p2
            return Function.from_coefficients(new_poly.coef[::-1])
        if _is_scalar(other):
            _, p1 = self._require_initialized()
            new_poly = p1 - other
            return Function.from_coefficients(new_poly.coef[::-1])
        return NotImplemented

    def __rsub__(self, other: Scalar) -> "Function":
        """Handles scalar subtraction from the right (e.g., 5 - func)."""
        if _is_scalar(other):
            _, p1 = self._require_initialized()
            new_poly = other - p1
            return Function.from_coefficients(new_poly.coef[::-1])
        return NotImplemented

    def __neg__(self) -> "Function":
        """Returns the negation of this function (-f)."""
        coeffs, _ = self._require_initialized()
        return Function.from_coefficients(-coeffs)

    def __pos__(self) -> "Function":
        """Returns a copy of this function (+f)."""
        coeffs, _ = self._require_initialized()
        return Function.from_coefficients(coeffs)

    def __pow__(self, power: int) -> "Function":
        """Raises the polynomial to a non-negative integer power."""
        _, p1 = self._require_initialized()
        if isinstance(power, bool) or not isinstance(power, int) or power < 0:
            raise ValueError("Power must be a non-negative integer.")
        if power == 0:
            return Function(0, [1])
        new_poly = p1**power
        return Function.from_coefficients(new_poly.coef[::-1])

    def _multiply_by_scalar(self, scalar: Scalar) -> "Function":
        """Helper method to multiply the function by a scalar constant."""
        coeffs, _ = self._require_initialized()

        if scalar == 0:
            return Function(0, [0])

        new_coefficients = self._strip_leading_zeros(coeffs * scalar)
        return Function.from_coefficients(new_coefficients)

    def _multiply_by_function(self, other: "Function") -> "Function":
        """Helper method for polynomial multiplication (Function * Function)."""
        _, p1 = self._require_initialized()
        _, p2 = other._require_initialized()

        new_poly = p1 * p2
        return Function.from_coefficients(new_poly.coef[::-1])

    def __mul__(self, other: Union["Function", Scalar]) -> "Function":
        """Multiplies the function by a numeric scalar or another Function."""
        if _is_scalar(other):
            return self._multiply_by_scalar(other)
        if isinstance(other, self.__class__):
            return self._multiply_by_function(other)
        return NotImplemented

    def __rmul__(self, scalar: Scalar) -> "Function":
        """Handles scalar multiplication from the right (e.g., 3 * func)."""
        if _is_scalar(scalar):
            return self._multiply_by_scalar(scalar)
        return NotImplemented

    def __imul__(self, other: Union["Function", Scalar]) -> "Function":
        """Performs in-place multiplication by a numeric scalar or another Function."""
        if _is_scalar(other):
            coeffs, _ = self._require_initialized()
            if other == 0:
                self._set_from_array(np.array([0.0], dtype=np.float64))
            else:
                new_coeffs = self._strip_leading_zeros(np.asarray(coeffs * other))
                self._set_from_array(np.asarray(new_coeffs))
            return self

        if isinstance(other, self.__class__):
            _, p1 = self._require_initialized()
            _, p2 = other._require_initialized()
            new_poly = p1 * p2
            new_coeffs = self._strip_leading_zeros(np.asarray(new_poly.coef[::-1]))
            self._set_from_array(np.asarray(new_coeffs))
            return self

        return NotImplemented

    def __eq__(self, other: object) -> bool:
        """
        Checks if two Function objects are equal by comparing
        their coefficients.
        """
        if not isinstance(other, Function):
            return NotImplemented

        if (
            not self._initialized
            or not other._initialized
            or self.poly_obj is None
            or other.poly_obj is None
        ):
            return False

        c1 = self.poly_obj.coef
        c2 = other.poly_obj.coef

        if c1.shape != c2.shape:
            return False

        return bool(np.allclose(c1, c2))

    def quadratic_solve(self) -> np.ndarray:
        """
        Calculates the exact roots (real or complex) of a quadratic function.

        Returns:
            np.ndarray: A sorted array containing the two roots. Returns
                float64 when both roots are real within floating-point tolerance,
                otherwise complex128.

        Raises:
            RuntimeError: If the function is not initialized.
            ValueError: If the function is not degree 2.
        """
        coeffs, _ = self._require_initialized()
        if self._largest_exponent != 2:
            raise ValueError(
                "Input function must be quadratic (degree 2) to use quadratic_solve."
            )

        a, b, c = coeffs

        discriminant = (b**2) - (4 * a * c)
        sqrt_discriminant = cmath.sqrt(discriminant)

        sign_b = 1 if (b.conjugate() * sqrt_discriminant).real >= 0 else -1

        root1 = (-b - sign_b * sqrt_discriminant) / (2 * a)

        if abs(root1) < 1e-15:
            root2 = (-b + sign_b * sqrt_discriminant) / (2 * a)
        else:
            root2 = (c / a) / root1

        roots = np.array([root1, root2], dtype=np.complex128)
        roots.sort()

        if np.all(np.abs(roots.imag) < 1e-15):
            return roots.real.astype(np.float64)

        return roots.astype(np.complex128)
