import cmath
import copy
import sys
from typing import List, Optional, Union
import warnings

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


def _is_cupy_available() -> bool:
    """Returns whether CuPy is available, respecting package-level overrides."""
    pkg = sys.modules.get(__package__ or "polysolve")
    if pkg is not None and hasattr(pkg, "_CUPY_AVAILABLE"):
        return bool(pkg._CUPY_AVAILABLE)
    return _CUPY_AVAILABLE


class Function:
    """
    Represents an exponential function (polynomial) of the form:
    c_0*x^n + c_1*x^(n-1) + ... + c_n
    """

    def __init__(
        self,
        largest_exponent: int,
        coefficients: Optional[List[Union[int, float, complex]]] = None,
    ) -> None:
        """
        Initializes a function with its highest degree.

        Args:
            largest_exponent (int): The largest exponent (n) in the function.
            coefficients (Optional[List[Union[int, float, complex]]]): Optional
                list of coefficients in descending power order.
        """
        self._largest_exponent = largest_exponent
        self.poly_obj: Optional[Polynomial] = None
        self._initialized = False

        if coefficients is not None:
            self.set_coeffs(coefficients)
            # Verify user provided exponent matches if they provided both
            if largest_exponent is not None and self._largest_exponent != largest_exponent:
                raise ValueError(
                    "Provided largest_exponent does not match coefficient list length."
                )
        elif largest_exponent is not None:
            self.coefficients: Optional[np.ndarray] = None
        else:
            raise ValueError("Must provide either coefficients or largest_exponent.")

    def set_coeffs(self, coefficients: List[Union[int, float, complex]]) -> None:
        """
        Sets the coefficients of the polynomial.

        Args:
            coefficients (List[Union[int, float, complex]]): A list of integer,
                float, or complex coefficients. The list size must be
                largest_exponent + 1.

        Raises:
            ValueError: If the input is invalid.
        """
        expected_size = self._largest_exponent + 1
        if len(coefficients) != expected_size:
            raise ValueError(
                f"Function with exponent {self._largest_exponent} requires {expected_size} coefficients, "
                f"but {len(coefficients)} were given."
            )
        if coefficients[0] == 0 and self._largest_exponent > 0:
            raise ValueError("The first constant (for the largest exponent) cannot be 0.")

        # Check for complex, then float, then int
        is_complex = any(isinstance(c, complex) for c in coefficients)

        # Choose the dtype based on the input
        if is_complex:
            target_dtype = np.complex128
        else:
            target_dtype = np.float64

        self.coefficients = np.array(coefficients, dtype=target_dtype)
        reversed_coeffs = coefficients[::-1]
        self.poly_obj = Polynomial(reversed_coeffs)

        self._largest_exponent = len(coefficients) - 1
        self._initialized = True

    def _check_initialized(self) -> None:
        """Raises a RuntimeError if the function coefficients have not been set."""
        if not self._initialized:
            raise RuntimeError("Function is not fully initialized. Call .set_coeffs() first.")

    @property
    def largest_exponent(self) -> int:
        """Returns the largest exponent of the function."""
        return self._largest_exponent

    @property
    def degree(self) -> int:
        """Returns the largest exponent of the function."""
        return self._largest_exponent

    def solve_y(self, x_val: float) -> float:
        """
        Solves for y given an x value. (i.e., evaluates the polynomial at x).

        Args:
            x_val (float): The x-value to evaluate.

        Returns:
            float: The resulting y-value.
        """
        self._check_initialized()
        return self.poly_obj(x_val)

    def differential(self) -> 'Function':
        """
        Calculates the derivative of the function.

        Returns:
            Function: A new Function object representing the derivative.
        """
        warnings.warn(
            "The 'differential' function has been renamed. Please use 'derivative' instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        self._check_initialized()
        if self._largest_exponent == 0:
            raise ValueError("Cannot differentiate a constant (Function of degree 0).")

        return self.derivative()

    def derivative(self) -> 'Function':
        """
        Calculates the derivative of the function.

        Returns:
            Function: A new Function object representing the derivative.
        """
        self._check_initialized()
        if self._largest_exponent == 0:
            diff_func = Function(0)
            diff_func.set_coeffs([0])
            return diff_func

        deriv_poly = self.poly_obj.deriv(1)
        new_coeffs = deriv_poly.coef[::-1].tolist()

        diff_func = Function(self._largest_exponent - 1)
        diff_func.set_coeffs(new_coeffs)
        return diff_func

    def nth_derivative(self, n: int) -> 'Function':
        """
        Calculates the nth derivative of the function.

        Args:
            n (int): The order of the derivative to calculate.

        Returns:
            Function: A new Function object representing the nth derivative.
        """
        self._check_initialized()

        if not isinstance(n, int) or n < 1:
            raise ValueError("Derivative order 'n' must be a positive integer.")

        if n > self.largest_exponent:
            diff_func = Function(0)
            diff_func.set_coeffs([0])
            return diff_func

        deriv_poly = self.poly_obj.deriv(n)
        new_coeffs = deriv_poly.coef[::-1].tolist()

        new_degree = self._largest_exponent - n
        diff_func = Function(new_degree)
        diff_func.set_coeffs(new_coeffs)
        return diff_func

    def integral(self, constant_of_integration: float = 0.0) -> 'Function':
        """Calculates the indefinite integral (antiderivative)."""
        self._check_initialized()

        # Integration naturally increases the degree by 1 (except for the zero polynomial)
        integ_poly = self.poly_obj.integ(m=1, k=[constant_of_integration])
        new_coeffs = integ_poly.coef[::-1].tolist()

        integral_func = Function(len(new_coeffs) - 1)
        integral_func.set_coeffs(new_coeffs)
        return integral_func

    def get_real_roots(
        self, options: Optional[GA_Options] = None, use_cuda: bool = False
    ) -> np.ndarray:
        """
        Uses a genetic algorithm to find the approximate real roots of the function (where y=0).

        Args:
            options (GA_Options): Configuration for the genetic algorithm.
            use_cuda (bool): If True, attempts to use CUDA for acceleration.

        Returns:
            np.ndarray: An array of approximate root values.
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
        Uses a genetic algorithm to find the approximate roots of the function (where y=0).

        Args:
            options (GA_Options): Configuration for the genetic algorithm.
            use_cuda (bool): If True, attempts to use CUDA for acceleration.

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
            y_val (Union[float, complex]): The target y-value.
            options (GA_Options): Configuration for the genetic algorithm.
            use_cuda (bool): If True, attempts to use CUDA for acceleration.

        Returns:
            np.ndarray: An array of approximate x-values.
        """
        self._check_initialized()
        if options is None:
            options = GA_Options()
        cupy_available = _is_cupy_available()

        if options.find_complex:
            target_y = complex(y_val)

            if use_cuda and cupy_available:
                return self._solve_complex_cuda(target_y, options)
            if use_cuda:
                # Warn if user wanted CUDA but it's not available
                warnings.warn(
                    "use_cuda=True was specified, but CuPy is not installed. "
                    "Falling back to NumPy (CPU) for complex roots.",
                    UserWarning,
                )
            return self._solve_complex_numpy(target_y, options)

        if isinstance(y_val, complex):
            if y_val.imag != 0:
                warnings.warn(
                    "Complex y_val passed but options.find_complex is False. "
                    "The imaginary part of y_val will be ignored.",
                    UserWarning,
                )
            target_y = float(y_val.real)
        else:
            target_y = float(y_val)

        if use_cuda and cupy_available:
            return self._solve_x_cuda(target_y, options)
        if use_cuda:
            warnings.warn(
                "use_cuda=True was specified, but CuPy is not installed. "
                "Falling back to NumPy (CPU). For GPU acceleration, "
                "install with 'pip install polysolve[cuda12]'.",
                UserWarning,
            )

        return self._solve_x_numpy(target_y, options)

    def _solve_x_numpy(self, y_val: float, options: GA_Options) -> np.ndarray:
        """Genetic algorithm implementation using NumPy (CPU)."""
        return solve_x_numpy(self.coefficients, y_val, options)

    def _solve_complex_numpy(self, y_val: complex, options: GA_Options) -> np.ndarray:
        """Complex-plane genetic algorithm implementation using NumPy (CPU)."""
        return solve_complex_numpy(self.coefficients, y_val, options)

    def _solve_x_cuda(self, y_val: float, options: GA_Options) -> np.ndarray:
        """Genetic algorithm implementation using CuPy (GPU/CUDA)."""
        return solve_x_cuda(self.coefficients, y_val, options)

    def _solve_complex_cuda(self, y_val: complex, options: GA_Options) -> np.ndarray:
        """Complex-plane genetic algorithm implementation using CuPy (GPU/CUDA)."""
        return solve_complex_cuda(self.coefficients, y_val, options)

    def __str__(self) -> str:
        """Returns a human-readable string representation of the function."""
        if not self._initialized:
            return "Uninitialized Function"

        return str(self.poly_obj)

    def __repr__(self) -> str:
        return f"Function(str='{self}')"

    def __add__(self, other: 'Function') -> 'Function':
        """Adds two Function objects."""
        self._check_initialized()
        other._check_initialized()

        # The Polynomial objects handle degree alignment and zero-trimming natively
        new_poly = self.poly_obj + other.poly_obj
        new_coeffs = new_poly.coef[::-1].tolist()

        result_func = Function(len(new_coeffs) - 1)
        result_func.set_coeffs(new_coeffs)
        return result_func

    def _strip_leading_zeros(self, coeffs: np.ndarray) -> np.ndarray:
        """Removes leading coefficients that are effectively zero."""
        while len(coeffs) > 1 and np.isclose(coeffs[0], 0):
            coeffs = coeffs[1:]
        return coeffs

    def __sub__(self, other: 'Function') -> 'Function':
        """Subtracts another Function object from this one."""
        self._check_initialized()
        other._check_initialized()

        new_poly = self.poly_obj - other.poly_obj
        new_coeffs = new_poly.coef[::-1].tolist()

        result_func = Function(len(new_coeffs) - 1)
        result_func.set_coeffs(new_coeffs)
        return result_func

    def _multiply_by_scalar(self, scalar: Union[int, float, complex]) -> 'Function':
        """Helper method to multiply the function by a scalar constant."""
        self._check_initialized()

        if scalar == 0:
            result_func = Function(0)
            result_func.set_coeffs([0])
            return result_func

        new_coefficients = self.coefficients * scalar
        new_coefficients = self._strip_leading_zeros(new_coefficients)

        result_func = Function(len(new_coefficients) - 1)
        result_func.set_coeffs(new_coefficients.tolist())
        return result_func

    def _multiply_by_function(self, other: 'Function') -> 'Function':
        """Helper method for polynomial multiplication (Function * Function)."""
        self._check_initialized()
        other._check_initialized()

        new_poly = self.poly_obj * other.poly_obj
        new_coeffs = new_poly.coef[::-1].tolist()

        result_func = Function(len(new_coeffs) - 1)
        result_func.set_coeffs(new_coeffs)
        return result_func

    def __mul__(self, other: Union['Function', int, float, complex]) -> 'Function':
        """Multiplies the function by a scalar (int, float, complex) or another Function."""
        if isinstance(other, (int, float, complex)):
            return self._multiply_by_scalar(other)
        elif isinstance(other, self.__class__):
            return self._multiply_by_function(other)
        else:
            return NotImplemented

    def __rmul__(self, scalar: Union[int, float, complex]) -> 'Function':
        """Handles scalar multiplication from the right (e.g., 3 * func)."""
        return self.__mul__(scalar)

    def __imul__(self, other: Union['Function', int, float, complex]) -> 'Function':
        """Performs in-place multiplication by a scalar or another Function."""
        self._check_initialized()

        if isinstance(other, (int, float, complex)):
            if other == 0:
                self._largest_exponent = 0
                self.set_coeffs([0])
            else:
                # Update the underlying poly_obj, then sync the legacy array
                self.poly_obj *= other
                self.coefficients = self.poly_obj.coef[::-1]
                self._largest_exponent = len(self.coefficients) - 1

        elif isinstance(other, self.__class__):
            other._check_initialized()
            self.poly_obj *= other.poly_obj
            self.coefficients = self.poly_obj.coef[::-1]
            self._largest_exponent = len(self.coefficients) - 1
        else:
            return NotImplemented

        return self

    def __eq__(self, other: object) -> bool:
        """
        Checks if two Function objects are equal by comparing
        their coefficients.
        """
        if not isinstance(other, Function):
            return NotImplemented

        if not self._initialized or not other._initialized:
            return False

        # Extract the auto-trimmed arrays from the modern API
        c1 = self.poly_obj.coef
        c2 = other.poly_obj.coef

        if c1.shape != c2.shape:
            return False

        # Retain np.allclose to protect against floating-point inaccuracies
        return np.allclose(c1, c2)

    def quadratic_solve(self) -> Optional[List[Union[complex, float]]]:
        """
        Calculates the roots (real or complex) of a quadratic function.

        Returns:
            Optional[List[complex]]: A sorted array containing the two roots.
        """
        self._check_initialized()
        if self.largest_exponent != 2:
            raise ValueError(
                "Input function must be quadratic (degree 2) to use quadratic_solve."
            )

        a, b, c = self.coefficients

        discriminant = (b**2) - (4 * a * c)
        sqrt_discriminant = cmath.sqrt(discriminant)

        if b.real >= 0:
            sign_b = 1
        else:
            sign_b = -1

        root1 = (-b - sign_b * sqrt_discriminant) / (2 * a)

        if abs(root1) < 1e-15:
            root2 = (-b + sign_b * sqrt_discriminant) / (2 * a)
        else:
            # Standard case: Use Vieta's formula
            root2 = (c / a) / root1

        roots = np.array([root1, root2])
        roots.sort()

        if np.all(np.abs(roots.imag) < 1e-15):
            return roots.real.astype(np.float64)

        return roots
