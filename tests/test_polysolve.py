import contextlib
import io
import math
import runpy
from typing import Any

import numpy as np
import numpy.testing as npt
import pytest

import polysolve
from polysolve import _CUPY_AVAILABLE, Function, GA_Options, GAOptions
from polysolve.kernels_cpu import (
    _calculate_ranks_complex_numba,
    _calculate_ranks_numba,
    _calculate_ranks_real_x_complex_coeffs_numba,
)


@pytest.fixture
def quadratic_func() -> Function:
    """Provides a standard quadratic function: 2x^2 - 3x - 5."""
    f = Function(largest_exponent=2)
    f.set_coeffs([2, -3, -5])
    return f


@pytest.fixture
def int_func() -> Function:
    """Provides a function for easy integral calculation: 3x^2 - 4x - 5."""
    f = Function(largest_exponent=2)
    f.set_coeffs([3, -4, -5])
    return f


@pytest.fixture
def linear_func() -> Function:
    """Provides a standard linear function: x + 10."""
    f = Function(largest_exponent=1)
    f.set_coeffs([1, 10])
    return f


@pytest.fixture
def m_func_1() -> Function:
    """Provides 2x^2 + 3x + 1."""
    return Function(2, [2, 3, 1])


@pytest.fixture
def m_func_2() -> Function:
    """Provides 5x - 4."""
    return Function(1, [5, -4])


@pytest.fixture
def base_func() -> Function:
    """Provides x^2 + 2x + 3."""
    return Function(2, [1, 2, 3])


@pytest.fixture
def complex_func() -> Function:
    """Provides x^2 + 2x + 2 (roots -1 +/- 1j)."""
    return Function(2, [1, 2, 2])


# --- Public Exports & Removed Deprecated APIs ---


def test_public_exports() -> None:
    """Tests that __version__ is a non-empty string and GAOptions aliases GA_Options."""
    assert isinstance(polysolve.__version__, str)
    assert len(polysolve.__version__) > 0
    assert GAOptions is GA_Options


def test_removed_deprecated_apis() -> None:
    """Confirms deprecated differential() and min_range/max_range kwargs were removed."""
    assert not hasattr(Function, "differential")

    with pytest.raises(TypeError):
        GA_Options(min_range=-10.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GA_Options(max_range=10.0)  # type: ignore[call-arg]


# --- Core Functionality Tests ---


def test_solve_y(quadratic_func: Function) -> None:
    """Tests if the function correctly evaluates y for a given x."""
    assert quadratic_func.solve_y(5) == 30.0
    assert quadratic_func.solve_y(0) == -5.0
    assert quadratic_func.solve_y(-1) == 0.0


def test_call_dunder(quadratic_func: Function) -> None:
    """Tests calling a Function instance directly via __call__."""
    assert quadratic_func(5) == 30.0
    assert quadratic_func(-1) == 0.0
    npt.assert_allclose(quadratic_func(np.array([-1.0, 0.0, 5.0])), [0.0, -5.0, 30.0])


def test_derivative(quadratic_func: Function) -> None:
    """Tests the calculation of the function's first derivative."""
    derivative = quadratic_func.derivative()
    assert derivative.largest_exponent == 1
    # The derivative of 2x^2 - 3x - 5 is 4x - 3
    assert np.array_equal(derivative.coefficients, [4, -3])


def test_nth_derivative(quadratic_func: Function) -> None:
    """Tests the calculation of the function's 2nd derivative."""
    derivative = quadratic_func.nth_derivative(2)
    assert derivative.largest_exponent == 0
    assert np.array_equal(derivative.coefficients, [4])


def test_integral(int_func: Function) -> None:
    """Tests the calculation of the function's integral."""
    integral = int_func.integral()
    assert integral.largest_exponent == 3
    assert np.array_equal(integral.coefficients, [1, -2, -5, 0])


def test_integral_custom_constant(int_func: Function) -> None:
    """Tests integral calculation with real and complex constants of integration."""
    integral = int_func.integral(constant_of_integration=42)
    assert integral.largest_exponent == 3
    assert np.array_equal(integral.coefficients, [1, -2, -5, 42])

    complex_integral = int_func.integral(constant_of_integration=2 + 3j)
    assert complex_integral.largest_exponent == 3
    assert complex_integral.coefficients is not None
    assert complex_integral.coefficients.dtype == np.complex128
    npt.assert_allclose(complex_integral.coefficients, [1, -2, -5, 2 + 3j])


def test_quadratic_solve(quadratic_func: Function) -> None:
    """Tests the analytical quadratic solver for exact roots."""
    roots = quadratic_func.quadratic_solve()
    assert isinstance(roots, np.ndarray)
    assert sorted(roots) == [-1.0, 2.5]


# --- Function Constructors, Immutability & String Representations ---


def test_function_constructors_and_leading_zeros() -> None:
    """Tests degree-based, sequence, from_coefficients, numpy array, and zero stripping."""
    f_seq = Function([2, -3, -5])
    f_cls = Function.from_coefficients([2, -3, -5])
    f_arr = Function(np.array([2, -3, -5]))
    f_deg = Function(2, [2, -3, -5])
    assert f_seq == f_cls == f_arr == f_deg

    f_stripped = Function([0, 0, 2, -3])
    assert f_stripped.degree == 1
    assert f_stripped.largest_exponent == 1
    assert np.array_equal(f_stripped.coefficients, [2, -3])

    f_zero = Function([0])
    assert f_zero.degree == 0
    assert np.array_equal(f_zero.coefficients, [0])

    f_all_zeros = Function([0, 0, 0])
    assert f_all_zeros.degree == 0
    assert np.array_equal(f_all_zeros.coefficients, [0])


def test_function_invalid_constructors() -> None:
    """Tests validation errors for invalid Function constructor arguments."""
    with pytest.raises(ValueError, match="largest_exponent must be >= 0"):
        Function(-1)
    with pytest.raises(TypeError, match="largest_exponent must be a non-negative int"):
        Function(None, [1, 2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be empty"):
        Function([])
    with pytest.raises(ValueError, match="Cannot pass 'coefficients'"):
        Function([1, 2], [1, 2])
    with pytest.raises(ValueError, match="non-negative integer"):
        Function(True)
    with pytest.raises(ValueError, match="requires 3 coefficients"):
        Function(2, [1, 2])
    with pytest.raises(ValueError, match="cannot be 0"):
        Function(2, [0, 1, 2])


def test_coefficients_are_read_only() -> None:
    """Tests that Function.coefficients is read-only initially and after __imul__."""
    f = Function([2, -3, -5])
    assert f.coefficients is not None
    with pytest.raises(ValueError):
        f.coefficients[0] = 99.0

    f *= 2
    assert f.coefficients is not None
    assert not f.coefficients.flags.writeable
    with pytest.raises(ValueError):
        f.coefficients[0] = 1.0

    f *= 1 + 2j
    assert f.coefficients is not None
    assert not f.coefficients.flags.writeable

    f *= Function([1, -1])
    assert f.coefficients is not None
    assert not f.coefficients.flags.writeable

    f *= 0
    assert f.coefficients is not None
    assert not f.coefficients.flags.writeable


def test_function_str_descending_formats() -> None:
    """Tests __str__ formatting across real, unit, zero, complex, and uninitialized cases."""
    assert str(Function(2)) == "Uninitialized Function"
    assert str(Function([2, -3, -5])) == "2x^2 - 3x - 5"
    assert str(Function([1.5, -2.25, 0.5])) == "1.5x^2 - 2.25x + 0.5"
    assert str(Function([1, -1, 1])) == "x^2 - x + 1"
    assert str(Function([-1, 1, -1])) == "-x^2 + x - 1"
    assert str(Function([3, 0, 0, -2])) == "3x^3 - 2"
    assert str(Function([0])) == "0"
    assert str(Function([5])) == "5"
    assert str(Function([-5])) == "-5"
    assert str(Function([1 + 2j, -3j, 4 - 5j])) == "(1+2j)x^2 + (-3j)x + (4-5j)"


def test_function_repr_reconstructible() -> None:
    """Tests that __repr__ reconstructs real/complex Functions and formats uninitialized."""
    uninit = Function(2)
    assert repr(uninit) == "Function(2)"

    for func in (Function([2, -3, -5]), Function([1 + 2j, -3j, 4 - 5j])):
        reconstructed = eval(repr(func), {"Function": Function})
        assert reconstructed == func


def test_uninitialized_function_raises_runtime_error(quadratic_func: Function) -> None:
    """Tests that all operations on an uninitialized Function raise RuntimeError."""
    uninit = Function(2)
    ops = [
        lambda: uninit.solve_y(1.0),
        lambda: uninit(1.0),
        lambda: uninit.derivative(),
        lambda: uninit.nth_derivative(1),
        lambda: uninit.integral(),
        lambda: uninit.quadratic_solve(),
        lambda: uninit.get_roots(),
        lambda: uninit.get_real_roots(),
        lambda: uninit.solve_x(0.0),
        lambda: uninit + quadratic_func,
        lambda: uninit - quadratic_func,
        lambda: -uninit,
        lambda: +uninit,
        lambda: uninit**2,
        lambda: uninit * 2,
        lambda: uninit.__imul__(2),
    ]
    for op in ops:
        with pytest.raises(RuntimeError, match="not fully initialized"):
            op()


# --- Arithmetic Operation & Dunder Tests ---


def test_addition_and_scalar_addition(quadratic_func: Function, linear_func: Function) -> None:
    """Tests Function + Function, Function + scalar, and scalar + Function."""
    result = quadratic_func + linear_func
    assert result.largest_exponent == 2
    assert np.array_equal(result.coefficients, [2, -2, 5])

    assert np.array_equal((quadratic_func + 5).coefficients, [2, -3, 0])
    assert np.array_equal((5 + quadratic_func).coefficients, [2, -3, 0])


def test_subtraction_and_scalar_subtraction(
    quadratic_func: Function, linear_func: Function
) -> None:
    """Tests Function - Function, Function - scalar, and scalar - Function."""
    result = quadratic_func - linear_func
    assert result.largest_exponent == 2
    assert np.array_equal(result.coefficients, [2, -4, -15])

    assert np.array_equal((quadratic_func - 5).coefficients, [2, -3, -10])
    assert np.array_equal((5 - quadratic_func).coefficients, [-2, 3, 10])


def test_neg_pos_and_pow(linear_func: Function) -> None:
    """Tests unary negation, unary plus, and polynomial exponentiation."""
    neg = -linear_func
    assert np.array_equal(neg.coefficients, [-1, -10])

    pos = +linear_func
    assert pos == linear_func
    assert pos is not linear_func

    assert (linear_func**0) == Function(0, [1])
    assert (linear_func**2) == Function([1, 20, 100])

    for bad_power in (True, -1, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            _ = linear_func**bad_power  # type: ignore[operator]


def test_scalar_multiplication(linear_func: Function) -> None:
    """Tests multiplication of a Function object by a scalar."""
    result = linear_func * 3
    assert result.largest_exponent == 1
    assert np.array_equal(result.coefficients, [3, 30])


def test_small_scalar_scaling_preserves_degree(quadratic_func: Function) -> None:
    """Tests that multiplying by 1e-9 preserves degree and matches in-place scaling."""
    f_mul = quadratic_func * 1e-9
    f_copy = Function.from_coefficients(quadratic_func.coefficients)  # type: ignore[arg-type]
    f_copy *= 1e-9

    assert f_mul.degree == 2
    assert f_copy.degree == 2
    assert f_mul == f_copy


def test_function_multiplication(m_func_1: Function, m_func_2: Function) -> None:
    """Tests multiplication of two Function objects."""
    result = m_func_1 * m_func_2
    assert result.largest_exponent == 3
    assert np.array_equal(result.coefficients, [10, 7, -7, -4])


def test_equality(base_func: Function) -> None:
    """Tests the __eq__ method for the Function class."""
    f_identical = Function(2, [1, 2, 3])
    assert base_func == f_identical

    assert base_func != Function(2, [1, 9, 3])
    assert base_func != Function(1, [1, 2])
    assert base_func != "some_string"
    assert base_func != 123
    assert base_func != Function(2)


def test_complex_scalar_multiplication() -> None:
    """Tests left and right multiplication by a complex scalar."""
    func = Function(1, [1, 2])
    expected = np.array([1 + 2j, 2 + 4j], dtype=np.complex128)

    res_left = func * (1 + 2j)
    res_right = (1 + 2j) * func

    assert res_left.coefficients is not None and res_left.coefficients.dtype == np.complex128
    assert res_right.coefficients is not None and res_right.coefficients.dtype == np.complex128
    npt.assert_allclose(res_left.coefficients, expected)
    npt.assert_allclose(res_right.coefficients, expected)


def test_multiply_by_zero_returns_zero_function(quadratic_func: Function) -> None:
    """Tests that multiplying a polynomial by 0 returns degree-0 zero Function."""
    result = quadratic_func * 0
    assert result.degree == 0
    assert np.array_equal(result.coefficients, [0])


def test_imul_variants() -> None:
    """Tests in-place multiplication by real scalar, complex scalar, Function, and 0."""
    f_scalar = Function(1, [1, 2])
    f_scalar_ref = f_scalar
    f_scalar *= 3
    assert f_scalar is f_scalar_ref
    assert f_scalar.degree == 1
    assert np.array_equal(f_scalar.coefficients, [3, 6])

    f_complex = Function(1, [1, 2])
    f_complex_ref = f_complex
    f_complex *= 1 + 2j
    assert f_complex is f_complex_ref
    npt.assert_allclose(f_complex.coefficients, np.array([1 + 2j, 2 + 4j]))

    f_poly = Function(1, [1, 1])
    f_poly_ref = f_poly
    f_poly *= Function(1, [1, -1])
    assert f_poly is f_poly_ref
    assert f_poly.degree == 2
    npt.assert_allclose(f_poly.coefficients, np.array([1, 0, -1]))

    f_zero = Function(2, [1, 2, 3])
    f_zero_ref = f_zero
    f_zero *= 0
    assert f_zero is f_zero_ref
    assert f_zero.degree == 0
    assert np.array_equal(f_zero.coefficients, [0])


def test_invalid_operands_raise_type_error(linear_func: Function) -> None:
    """Tests that +, -, *, and *= with unsupported types raise TypeError."""
    with pytest.raises(TypeError):
        _ = linear_func + "bad"  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = linear_func - "bad"  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = linear_func * "bad"  # type: ignore[operator]
    with pytest.raises(TypeError):
        linear_func *= "bad"  # type: ignore[operator]


def test_subtraction_cancelling_leading_term() -> None:
    """Tests that subtraction cancelling the leading term reduces degree."""
    f1 = Function(2, [2, 3, 5])
    f2 = Function(2, [2, 1, 1])
    result = f1 - f2
    assert result.degree == 1
    assert np.array_equal(result.coefficients, [2, 4])


# --- Calculus & Degree-0 Edge Cases ---


def test_degree_zero_derivative() -> None:
    """Tests that the derivative of a constant polynomial is degree-0 zero."""
    const = Function(0, [5])
    deriv = const.derivative()
    assert deriv.degree == 0
    assert np.array_equal(deriv.coefficients, [0])


def test_nth_derivative_edge_cases(quadratic_func: Function) -> None:
    """Tests nth_derivative validation (including bool) and orders exceeding degree."""
    for bad_n in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            quadratic_func.nth_derivative(bad_n)  # type: ignore[arg-type]

    high_deriv = quadratic_func.nth_derivative(5)
    assert high_deriv.degree == 0
    assert np.array_equal(high_deriv.coefficients, [0])


def test_zero_polynomial_integral() -> None:
    """Tests integrating the zero polynomial with default and custom constants."""
    zero_func = Function(0, [0])

    default_int = zero_func.integral()
    assert default_int.degree == 0
    assert np.array_equal(default_int.coefficients, [0])

    custom_int = zero_func.integral(constant_of_integration=7.5)
    assert custom_int.degree == 0
    assert np.array_equal(custom_int.coefficients, [7.5])


# --- Analytical quadratic_solve Edge Cases ---


def test_quadratic_solve_edge_cases(
    complex_func: Function, linear_func: Function
) -> None:
    """Tests complex roots, zero-root Vieta branch, and non-quadratic error."""
    c_roots = complex_func.quadratic_solve()
    npt.assert_allclose(c_roots, np.array([-1.0 - 1.0j, -1.0 + 1.0j]))

    zero_root_func = Function(2, [1, -3, 0])
    npt.assert_allclose(zero_root_func.quadratic_solve(), np.array([0.0, 3.0]))

    with pytest.raises(ValueError, match="degree 2"):
        linear_func.quadratic_solve()


def test_quadratic_solve_complex_stability() -> None:
    """Tests Citardauq stability on a badly scaled complex-coefficient quadratic."""
    func = Function(2, [1, -1e8j, 1])
    roots = func.quadratic_solve()
    assert isinstance(roots, np.ndarray)
    assert roots.dtype == np.complex128
    assert roots.shape == (2,)

    small_root, large_root = sorted(roots, key=abs)
    assert abs(func(small_root)) < 1e-6
    rel_res_large = abs(func(large_root)) / max(1.0, abs(-1e8j * large_root))
    assert rel_res_large < 1e-6


# --- GA_Options Defaults, Validation & Boundaries ---


def test_ga_options_defaults() -> None:
    """Tests v1.0.0 GA_Options defaults."""
    opts = GA_Options()
    assert opts.num_of_generations == 25
    assert opts.polish is True
    assert opts.seed is None


def test_ga_options_ratio_validation() -> None:
    """Tests that GA_Options rejects ratios summing above 1.0, negative, or non-finite values."""
    with pytest.raises(ValueError, match="sum of elite_ratio"):
        GA_Options(elite_ratio=0.5, crossover_ratio=0.4, mutation_ratio=0.2)

    for bad_val in (-0.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            GA_Options(elite_ratio=bad_val)
        with pytest.raises(ValueError):
            GA_Options(crossover_ratio=bad_val)
        with pytest.raises(ValueError):
            GA_Options(mutation_ratio=bad_val)

    # IEEE-754 sum 0.1 + 0.2 + 0.7 exceeds 1.0 by ~1e-16 and must be accepted.
    opts = GA_Options(elite_ratio=0.1, crossover_ratio=0.2, mutation_ratio=0.7)
    assert math.isclose(opts.elite_ratio + opts.crossover_ratio + opts.mutation_ratio, 1.0)


def test_ga_options_full_field_validation() -> None:
    """Tests validation across all integer, real, bool, and seed GA_Options fields."""
    for bad_int in (0, -1, True, 1.5, "10"):
        with pytest.raises(ValueError, match="num_of_generations"):
            GA_Options(num_of_generations=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="data_size"):
            GA_Options(data_size=bad_int)  # type: ignore[arg-type]

    for bad_mut in (-0.1, True, "0.1", math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="mutation_strength"):
            GA_Options(mutation_strength=bad_mut)  # type: ignore[arg-type]

    for bad_perc in (0.0, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="selection_percentile"):
            GA_Options(selection_percentile=bad_perc)

    for bad_alpha in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="blend_alpha"):
            GA_Options(blend_alpha=bad_alpha)

    for bad_prec in (-1, True, 1.5):
        with pytest.raises(ValueError, match="root_precision"):
            GA_Options(root_precision=bad_prec)  # type: ignore[arg-type]

    for bad_bool in (1, 0, "true", None):
        with pytest.raises(ValueError, match="polish"):
            GA_Options(polish=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="find_complex"):
            GA_Options(find_complex=bad_bool)  # type: ignore[arg-type]

    assert GA_Options(seed=0).seed == 0
    assert GA_Options(seed=42).seed == 42
    for bad_seed in (-1, True, 1.5, "42"):
        with pytest.raises(ValueError, match="seed must be an integer >= 0"):
            GA_Options(seed=bad_seed)  # type: ignore[arg-type]


def test_ga_options_precision_warning() -> None:
    """Tests that root_precision > 15 emits a UserWarning."""
    with pytest.warns(UserWarning, match="root_precision=16"):
        GA_Options(root_precision=16)


@pytest.mark.parametrize(
    "opts",
    [
        GA_Options(num_of_generations=2, data_size=50, selection_percentile=1.0, seed=42),
        GA_Options(
            num_of_generations=2,
            data_size=50,
            elite_ratio=1.0,
            crossover_ratio=0.0,
            mutation_ratio=0.0,
            seed=42,
        ),
        GA_Options(num_of_generations=2, data_size=10, selection_percentile=0.05, seed=42),
        GA_Options(num_of_generations=2, data_size=1, seed=42),
    ],
)
def test_ga_options_boundary_runs_do_not_crash(
    quadratic_func: Function, opts: GA_Options
) -> None:
    """Tests that extreme valid GA_Options boundaries execute without errors."""
    real_roots = quadratic_func.get_real_roots(opts, use_cuda=False)
    complex_roots = quadratic_func.get_roots(opts, use_cuda=False)
    assert isinstance(real_roots, np.ndarray)
    assert real_roots.dtype == np.float64
    assert isinstance(complex_roots, np.ndarray)
    assert complex_roots.dtype == np.complex128


# --- Genetic Algorithm Root-Finding Tests (Seeded & Deterministic) ---


def test_get_real_roots_numpy(quadratic_func: Function) -> None:
    """Tests deterministic NumPy GA real root-finding."""
    ga_opts = GA_Options(
        num_of_generations=25,
        data_size=20000,
        selection_percentile=0.66,
        root_precision=2,
        seed=42,
    )
    roots = quadratic_func.get_real_roots(ga_opts, use_cuda=False)
    npt.assert_allclose(np.sort(roots), np.array([-1.0, 2.5]), atol=1e-2)


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy/CUDA unavailable.")
def test_get_real_roots_cuda(quadratic_func: Function) -> None:
    """Tests deterministic CUDA GA real root-finding."""
    ga_opts = GA_Options(
        num_of_generations=25,
        data_size=20000,
        selection_percentile=0.66,
        root_precision=2,
        seed=42,
    )
    roots = quadratic_func.get_real_roots(ga_opts, use_cuda=True)
    npt.assert_allclose(np.sort(roots), np.array([-1.0, 2.5]), atol=1e-2)


def test_get_roots_numpy(complex_func: Function) -> None:
    """Tests deterministic NumPy GA complex root-finding."""
    ga_opts = GA_Options(
        num_of_generations=25,
        data_size=20000,
        selection_percentile=0.66,
        root_precision=2,
        seed=42,
    )
    roots = complex_func.get_roots(ga_opts, use_cuda=False)
    npt.assert_allclose(np.sort(roots), np.array([-1.0 - 1.0j, -1.0 + 1.0j]), atol=1e-2)


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy/CUDA unavailable.")
def test_get_roots_cuda(complex_func: Function) -> None:
    """Tests deterministic CUDA GA complex root-finding."""
    ga_opts = GA_Options(
        num_of_generations=25,
        data_size=20000,
        selection_percentile=0.66,
        root_precision=2,
        seed=42,
    )
    roots = complex_func.get_roots(ga_opts, use_cuda=True)
    npt.assert_allclose(np.sort(roots), np.array([-1.0 - 1.0j, -1.0 + 1.0j]), atol=1e-2)


def test_ga_seed_reproducibility_numpy(
    quadratic_func: Function, complex_func: Function
) -> None:
    """Tests deterministic CPU root-finding repeatability when GA_Options.seed is set."""
    ga_opts = GA_Options(num_of_generations=25, data_size=20000, root_precision=2, seed=42)

    real_r1 = quadratic_func.get_real_roots(ga_opts, use_cuda=False)
    real_r2 = quadratic_func.get_real_roots(ga_opts, use_cuda=False)
    assert real_r1.size == 2
    assert np.array_equal(real_r1, real_r2)
    npt.assert_allclose(real_r1, np.array([-1.0, 2.5]), atol=1e-2)

    comp_r1 = complex_func.get_roots(ga_opts, use_cuda=False)
    comp_r2 = complex_func.get_roots(ga_opts, use_cuda=False)
    assert comp_r1.size == 2
    assert np.array_equal(comp_r1, comp_r2)
    npt.assert_allclose(comp_r1, np.array([-1.0 - 1.0j, -1.0 + 1.0j]), atol=1e-2)


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy/CUDA unavailable.")
def test_ga_seed_reproducibility_cuda(
    quadratic_func: Function, complex_func: Function
) -> None:
    """Tests deterministic CUDA root-finding repeatability when GA_Options.seed is set."""
    ga_opts = GA_Options(num_of_generations=25, data_size=20000, root_precision=2, seed=42)

    real_r1 = quadratic_func.get_real_roots(ga_opts, use_cuda=True)
    real_r2 = quadratic_func.get_real_roots(ga_opts, use_cuda=True)
    assert real_r1.size == 2
    assert np.array_equal(real_r1, real_r2)
    npt.assert_allclose(real_r1, np.array([-1.0, 2.5]), atol=1e-2)

    comp_r1 = complex_func.get_roots(ga_opts, use_cuda=True)
    comp_r2 = complex_func.get_roots(ga_opts, use_cuda=True)
    assert comp_r1.size == 2
    assert np.array_equal(comp_r1, comp_r2)
    npt.assert_allclose(comp_r1, np.array([-1.0 - 1.0j, -1.0 + 1.0j]), atol=1e-2)


# --- Default Convergence, Polish, Higher Degrees, Scaling & Special Roots ---


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_default_ga_options_convergence(
    quadratic_func: Function, complex_func: Function, use_cuda: bool
) -> None:
    """Tests out-of-the-box GA_Options(seed=42) convergence on real, complex, and cubic polys."""
    opts = GA_Options(seed=42)

    npt.assert_allclose(
        quadratic_func.get_real_roots(opts, use_cuda=use_cuda),
        np.array([-1.0, 2.5]),
        atol=1e-5,
    )
    npt.assert_allclose(
        complex_func.get_roots(opts, use_cuda=use_cuda),
        np.array([-1.0 - 1.0j, -1.0 + 1.0j]),
        atol=1e-5,
    )

    cubic = Function.from_coefficients(np.poly([1.0, 2.0, 3.0]))
    npt.assert_allclose(
        cubic.get_real_roots(opts, use_cuda=use_cuda),
        np.array([1.0, 2.0, 3.0]),
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "roots_expected",
    [
        np.array([-3.0, 1.0, 2.0]),
        np.array([-2.0, -1.0, 1.0, 3.0]),
        np.array([-2.0, -1.0, 0.5, 1.5, 3.0]),
    ],
    ids=["cubic", "quartic", "quintic"],
)
@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_higher_degree_real_roots(roots_expected: np.ndarray, use_cuda: bool) -> None:
    """Tests cubic, quartic, and quintic root-finding on CPU and CUDA."""
    poly = Function.from_coefficients(np.poly(roots_expected))
    opts = GA_Options(
        num_of_generations=40,
        data_size=100000,
        selection_percentile=0.9,
        seed=42,
    )
    found = poly.get_real_roots(opts, use_cuda=use_cuda)
    npt.assert_allclose(found, roots_expected, atol=1e-5)


def test_polish_true_vs_false(quadratic_func: Function) -> None:
    """Tests that Newton-Raphson polishing refines roots to machine accuracy."""
    unpolished_opts = GA_Options(
        num_of_generations=15,
        data_size=20000,
        root_precision=5,
        polish=False,
        seed=42,
    )
    polished_opts = GA_Options(
        num_of_generations=15,
        data_size=20000,
        root_precision=5,
        polish=True,
        seed=42,
    )

    unpolished = quadratic_func.get_real_roots(unpolished_opts, use_cuda=False)
    polished = quadratic_func.get_real_roots(polished_opts, use_cuda=False)

    npt.assert_allclose(polished, np.array([-1.0, 2.5]), atol=1e-12)
    assert max(abs(quadratic_func(r)) for r in polished) < 1e-12
    assert unpolished.size < polished.size or max(
        abs(quadratic_func(r)) for r in unpolished
    ) > max(abs(quadratic_func(r)) for r in polished)


@pytest.mark.parametrize("scale", [1e-6, 1e6])
@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_scale_invariance(scale: float, use_cuda: bool) -> None:
    """Tests scale-invariant root-finding for 1e-6 * (x^2 - 1) and 1e6 * (x^2 - 1)."""
    poly = scale * Function([1, 0, -1])
    opts = GA_Options(seed=42)
    found = poly.get_real_roots(opts, use_cuda=use_cuda)
    npt.assert_allclose(found, np.array([-1.0, 1.0]), atol=1e-5)


@pytest.mark.parametrize(
    ("root_val", "multiplicity", "tol"),
    [(1.0, 2, 1e-4), (2.0, 3, 1e-4)],
    ids=["double_root", "triple_root"],
)
@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_repeated_roots_clustered(
    root_val: float, multiplicity: int, tol: float, use_cuda: bool
) -> None:
    """Tests that repeated roots cluster into a single root entry."""
    poly = Function.from_coefficients(np.poly([root_val] * multiplicity))
    opts = GA_Options(seed=42)
    found = poly.get_real_roots(opts, use_cuda=use_cuda)
    assert found.shape == (1,)
    npt.assert_allclose(found, np.array([root_val]), atol=tol)


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_root_at_zero(use_cuda: bool) -> None:
    """Tests finding roots of x^3 - x including x = 0."""
    poly = Function([1, 0, -1, 0])
    opts = GA_Options(
        num_of_generations=25,
        data_size=100000,
        selection_percentile=0.95,
        seed=42,
    )
    found = poly.get_real_roots(opts, use_cuda=use_cuda)
    npt.assert_allclose(found, np.array([-1.0, 0.0, 1.0]), atol=1e-5)


def test_close_distinct_roots() -> None:
    """Tests resolving close distinct roots (x - 1)(x - 1.0001) at root_precision=5."""
    poly = Function.from_coefficients(np.poly([1.0, 1.0001]))
    opts = GA_Options(root_precision=5, seed=42)
    found = poly.get_real_roots(opts, use_cuda=False)
    npt.assert_allclose(found, np.array([1.0, 1.0001]), atol=1e-6)


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
)
def test_complex_coefficient_polynomial_roots(use_cuda: bool) -> None:
    """Tests real and complex root-finding on (x - 2)(x - 1j)."""
    poly = Function.from_coefficients(np.poly([2.0, 1j]))
    opts = GA_Options(seed=42)

    real_roots = poly.get_real_roots(opts, use_cuda=use_cuda)
    assert real_roots.dtype == np.float64
    npt.assert_allclose(real_roots, np.array([2.0]), atol=1e-5)

    all_roots = poly.get_roots(opts, use_cuda=use_cuda)
    assert all_roots.dtype == np.complex128
    npt.assert_allclose(all_roots, np.array([1j, 2.0 + 0j]), atol=1e-5)


# --- Numba Fitness Kernel Guards ---


def test_numba_real_rank_guards_inf_nan_overflow() -> None:
    """Tests that _calculate_ranks_numba returns 0.0 on inf, nan, and overflow."""
    solutions = np.array([np.inf, -np.inf, np.nan, 1e308, 0.0], dtype=np.float64)
    coeffs = np.array([1.0, 0.0, -1.0], dtype=np.float64)
    ranks = np.empty_like(solutions)

    _calculate_ranks_numba(solutions, coeffs, 0.0, ranks)

    assert np.all(ranks[:4] == 0.0)
    assert np.isclose(ranks[4], 1.0 / (1.0 + 1e-15))


def test_numba_complex_rank_guards_inf_nan_overflow() -> None:
    """Tests that _calculate_ranks_complex_numba returns 0.0 on inf, nan, and overflow."""
    solutions = np.array(
        [complex(np.inf, 0.0), complex(0.0, np.nan), complex(1e200, 1e200), 1.0j],
        dtype=np.complex128,
    )
    coeffs = np.array([1.0, 0.0, 1.0], dtype=np.complex128)
    ranks = np.empty(solutions.shape[0], dtype=np.float64)

    _calculate_ranks_complex_numba(solutions, coeffs, 0.0j, ranks)

    assert np.all(ranks[:3] == 0.0)
    assert np.isclose(ranks[3], 1e15)


def test_numba_real_x_complex_coeffs_rank_guards_inf_nan_overflow() -> None:
    """Tests that _calculate_ranks_real_x_complex_coeffs_numba guards inf, nan, and overflow."""
    solutions = np.array([np.inf, -np.inf, np.nan, 1e308, 2.0], dtype=np.float64)
    coeffs = np.array([1.0 + 0.0j, -2.0 - 1.0j, 2.0j], dtype=np.complex128)
    ranks = np.empty(solutions.shape[0], dtype=np.float64)

    _calculate_ranks_real_x_complex_coeffs_numba(solutions, coeffs, 0.0j, ranks)

    assert np.all(ranks[:4] == 0.0)
    assert np.isclose(ranks[4], 1e15)


# --- solve_x Edge Cases, Empty Results, Warnings & Fallbacks ---


def test_solve_x_nonzero_y_val(quadratic_func: Function) -> None:
    """Tests solve_x finds x where 2x^2 - 3x - 5 == 30 (x = -3.5, 5.0)."""
    ga_opts = GA_Options(
        num_of_generations=40,
        data_size=50000,
        root_precision=2,
        find_complex=False,
        seed=42,
    )
    roots = quadratic_func.solve_x(30.0, ga_opts, use_cuda=False)
    npt.assert_allclose(np.sort(roots), np.array([-3.5, 5.0]), atol=1e-2)


def test_solve_x_degree_zero_constant() -> None:
    """Tests degree-0 solve_x raises on matching y_val and returns typed empty array otherwise."""
    const = Function(0, [5.0])

    with pytest.raises(ValueError, match="equals target y_val everywhere"):
        const.solve_x(5.0, GA_Options(find_complex=False))
    with pytest.raises(ValueError, match="equals target y_val everywhere"):
        const.solve_x(5.0 + 0.0j, GA_Options(find_complex=True))

    empty_real = const.solve_x(2.0, GA_Options(find_complex=False))
    assert empty_real.size == 0
    assert empty_real.dtype == np.float64

    empty_complex = const.solve_x(2.0, GA_Options(find_complex=True))
    assert empty_complex.size == 0
    assert empty_complex.dtype == np.complex128


def test_solve_x_complex_y_warns_when_find_complex_false(
    quadratic_func: Function,
) -> None:
    """Tests that complex y_val warns when find_complex is False."""
    ga_opts = GA_Options(num_of_generations=2, data_size=100, find_complex=False, seed=42)
    with pytest.warns(UserWarning, match="imaginary part"):
        quadratic_func.solve_x(1.0 + 2.0j, ga_opts, use_cuda=False)


def test_get_real_roots_empty_when_no_real_roots() -> None:
    """Tests empty float64 array return when a polynomial has no real roots."""
    no_real = Function(2, [1, 0, 1])
    ga_opts = GA_Options(num_of_generations=5, data_size=1000, root_precision=5, seed=42)
    roots = no_real.get_real_roots(ga_opts, use_cuda=False)
    assert roots.size == 0
    assert roots.dtype == np.float64


def test_empty_complex_result_has_complex128_dtype() -> None:
    """Tests that an empty complex solver result preserves dtype=np.complex128."""
    poly = Function(2, [1, 0, 1])
    opts = GA_Options(
        num_of_generations=1,
        data_size=5,
        root_precision=15,
        polish=False,
        find_complex=True,
        seed=42,
    )
    roots = poly.get_roots(opts, use_cuda=False)
    assert roots.size == 0
    assert roots.dtype == np.complex128


def test_cuda_fallback_when_cupy_unavailable(
    monkeypatch: pytest.MonkeyPatch, quadratic_func: Function
) -> None:
    """Tests CPU fallback and UserWarning when CuPy is unavailable."""
    monkeypatch.setattr(polysolve, "_CUPY_AVAILABLE", False)
    calls: list[str] = []

    def fake_real(y_val: float, options: GA_Options) -> np.ndarray:
        calls.append("real")
        return np.array([], dtype=np.float64)

    def fake_complex(y_val: complex, options: GA_Options) -> np.ndarray:
        calls.append("complex")
        return np.array([], dtype=np.complex128)

    monkeypatch.setattr(quadratic_func, "_solve_x_numpy", fake_real)
    monkeypatch.setattr(quadratic_func, "_solve_complex_numpy", fake_complex)
    small_opts = GA_Options(num_of_generations=1, data_size=100, seed=42)

    with pytest.warns(UserWarning, match="CuPy is not installed"):
        quadratic_func.get_real_roots(small_opts, use_cuda=True)

    with pytest.warns(UserWarning, match="CuPy is not installed"):
        quadratic_func.get_roots(small_opts, use_cuda=True)

    assert calls == ["real", "complex"]


def test_module_cli_smoke() -> None:
    """Smoke-tests `python -m polysolve` execution and stdout output."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_module("polysolve", run_name="__main__")
    output = buf.getvalue()
    assert "Demonstrating Functionality" in output
    assert "Function Arithmetic" in output


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy/CUDA unavailable.")
def test_cuda_shared_memory_fallback_reports_degree() -> None:
    """Tests that exceeding GPU shared memory warns with the polynomial degree."""
    import cupy

    max_shared_mem = int(cupy.cuda.Device().attributes["MaxSharedMemoryPerBlock"])
    degree = (max_shared_mem // 8) + 16
    coeffs = np.zeros(degree + 1, dtype=np.float64)
    coeffs[0] = 1.0
    coeffs[-1] = -1.0
    poly = Function.from_coefficients(coeffs)
    opts: Any = GA_Options(num_of_generations=1, data_size=64, seed=42)

    with pytest.warns(UserWarning, match=rf"Polynomial degree \({degree}\) exceeds"):
        poly.get_real_roots(opts, use_cuda=True)


def _bini_backward_error(coeffs: np.ndarray, roots: np.ndarray) -> float:
    """Computes mean overflow-safe Bini relative backward error for tests."""
    z = np.asarray(roots, dtype=np.complex128)
    c = np.asarray(coeffs, dtype=np.complex128)
    ca = np.abs(c)
    err = np.empty(z.shape, dtype=np.float64)
    small = np.abs(z) <= 1.0
    if np.any(small):
        zs = z[small]
        az = np.abs(zs)
        p = np.full(zs.shape, c[0], dtype=np.complex128)
        b = np.full(zs.shape, ca[0], dtype=np.float64)
        for ck, cak in zip(c[1:], ca[1:]):
            p = p * zs + ck
            b = b * az + cak
        err[small] = np.abs(p) / np.maximum(b, 1e-300)
    large = ~small
    if np.any(large):
        zl = z[large]
        w = 1.0 / zl
        aw = np.abs(w)
        rev = c[::-1]
        reva = ca[::-1]
        q = np.full(w.shape, rev[0], dtype=np.complex128)
        b = np.full(w.shape, reva[0], dtype=np.float64)
        for ck, cak in zip(rev[1:], reva[1:]):
            q = q * w + ck
            b = b * aw + cak
        err[large] = np.abs(q) / np.maximum(b, 1e-300)
    return float(np.mean(err))


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable.")),
    ],
    ids=["cpu", "cuda"],
)
@pytest.mark.parametrize("deg", [20, 40])
@pytest.mark.parametrize("is_complex_coeffs", [False, True])
def test_high_degree_full_recall_and_precision(
    use_cuda: bool, deg: int, is_complex_coeffs: bool
) -> None:
    """Tests Aberth-Ehrlich polish finds all deg roots at machine precision."""
    rng = np.random.default_rng(123 + deg)
    if is_complex_coeffs:
        coeffs = rng.uniform(-1.0, 1.0, deg + 1) + 1j * rng.uniform(-1.0, 1.0, deg + 1)
    else:
        coeffs = rng.uniform(0.0, 1.0, deg + 1)
    poly = Function.from_coefficients(coeffs)
    opts = GA_Options(
        num_of_generations=15,
        data_size=5000,
        root_precision=12,
        find_complex=True,
        polish=True,
        seed=42,
    )
    roots = poly.get_roots(opts, use_cuda=use_cuda)
    assert roots.dtype == np.complex128
    assert roots.size == deg
    assert _bini_backward_error(coeffs, roots) < 1e-12


def test_ill_conditioned_stability_beats_numpy() -> None:
    """Tests PolySolve achieves lower backward error than np.roots on ill-conditioned polynomials."""
    opts = GA_Options(
        num_of_generations=15,
        data_size=5000,
        root_precision=12,
        find_complex=True,
        polish=True,
        seed=42,
    )

    rng = np.random.default_rng(7)
    c_tiny = rng.uniform(-1.0, 1.0, 31)
    c_tiny[0] = 1e-12
    ps_tiny = Function.from_coefficients(c_tiny).get_roots(opts, use_cuda=False)
    np_tiny = np.roots(c_tiny)
    assert ps_tiny.size == 30
    ps_err = _bini_backward_error(c_tiny, ps_tiny)
    np_err = _bini_backward_error(c_tiny, np_tiny)
    assert ps_err < 1e-13
    assert ps_err < np_err

    c_spread = np.array([1e-12, 1.0, -1e6, 1e12, -1e6, 1.0, 1e-12], dtype=np.float64)
    ps_spread = Function.from_coefficients(c_spread).get_roots(opts, use_cuda=False)
    np_spread = np.roots(c_spread)
    assert ps_spread.size == 6
    ps_spread_err = _bini_backward_error(c_spread, ps_spread)
    np_spread_err = _bini_backward_error(c_spread, np_spread)
    assert ps_spread_err < 1e-13
    assert ps_spread_err < np_spread_err


# --- High-Degree get_real_roots & Pure-GA Implicit Maehly Deflation Tests ---


def test_ga_options_deflate_default_and_validation() -> None:
    """Tests GA_Options.deflate defaults to False and rejects non-bool values."""
    assert GA_Options().deflate is False
    assert GA_Options(deflate=True).deflate is True

    for bad_val in (1, 0, "true", None):
        with pytest.raises(ValueError, match="deflate must be a bool"):
            GA_Options(deflate=bad_val)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable."),
        ),
    ],
    ids=["cpu", "cuda"],
)
def test_high_degree_get_real_roots_full_recall(use_cuda: bool) -> None:
    """Tests get_real_roots achieves 100% recall on Wilkinson-15, deg-12 real, and mixed high-degree."""
    opts = GA_Options(
        num_of_generations=15,
        data_size=5000,
        root_precision=10,
        find_complex=False,
        polish=True,
        seed=42,
    )

    wilk_expected = np.arange(1.0, 16.0, dtype=np.float64)
    wilk_poly = Function.from_coefficients(np.poly(wilk_expected))
    wilk_roots = wilk_poly.get_real_roots(opts, use_cuda=use_cuda)
    assert wilk_roots.dtype == np.float64
    assert wilk_roots.size == 15
    npt.assert_allclose(wilk_roots, wilk_expected, atol=1e-4)

    deg12_expected = np.linspace(-5.0, 5.0, 12, dtype=np.float64)
    deg12_poly = Function.from_coefficients(np.poly(deg12_expected))
    deg12_roots = deg12_poly.get_real_roots(opts, use_cuda=use_cuda)
    assert deg12_roots.dtype == np.float64
    assert deg12_roots.size == 12
    npt.assert_allclose(deg12_roots, deg12_expected, atol=1e-6)

    # (x - 1)(x + 2)(x^20 + 1)
    factor_real = Function.from_coefficients(np.poly([1.0, -2.0]))
    factor_complex = np.zeros(21, dtype=np.float64)
    factor_complex[0] = 1.0
    factor_complex[-1] = 1.0
    mixed_poly = factor_real * Function.from_coefficients(factor_complex)
    mixed_roots = mixed_poly.get_real_roots(opts, use_cuda=use_cuda)
    assert mixed_roots.dtype == np.float64
    assert mixed_roots.size == 2
    npt.assert_allclose(mixed_roots, np.array([-2.0, 1.0]), atol=1e-6)

    # Regression: root_precision=12 must not duplicate roots via snap concatenation
    hp_opts = GA_Options(
        num_of_generations=15,
        data_size=5000,
        root_precision=12,
        find_complex=False,
        polish=True,
        seed=42,
    )
    wilk_hp = wilk_poly.get_real_roots(hp_opts, use_cuda=use_cuda)
    assert wilk_hp.size == 15
    npt.assert_allclose(wilk_hp, wilk_expected, atol=1e-4)

    from numpy.polynomial.chebyshev import Chebyshev

    cheb20_expected = np.sort(np.cos((2 * np.arange(1, 21) - 1) * np.pi / 40.0))
    cheb20_coeffs = Chebyshev.basis(20).convert(kind=np.polynomial.Polynomial).coef[::-1]
    cheb20_roots = Function.from_coefficients(cheb20_coeffs).get_real_roots(
        hp_opts, use_cuda=use_cuda
    )
    assert cheb20_roots.size == 20
    npt.assert_allclose(cheb20_roots, cheb20_expected, atol=1e-9)


@pytest.mark.parametrize(
    "use_cuda",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CUDA unavailable."),
        ),
    ],
    ids=["cpu", "cuda"],
)
def test_pure_ga_implicit_deflation_real_and_complex(use_cuda: bool) -> None:
    """Tests opt-in deflate=True with polish=False recovers all roots via implicit Maehly deflation."""
    real_expected = np.array([-2.0, 0.5, 3.0], dtype=np.float64)
    real_poly = Function.from_coefficients(np.poly(real_expected))
    real_opts = GA_Options(
        num_of_generations=60,
        data_size=50000,
        root_precision=2,
        mutation_strength=0.01,
        selection_percentile=0.5,
        find_complex=False,
        polish=False,
        deflate=True,
        seed=42,
    )
    r1 = real_poly.get_real_roots(real_opts, use_cuda=use_cuda)
    r2 = real_poly.get_real_roots(real_opts, use_cuda=use_cuda)
    assert r1.dtype == np.float64
    assert np.array_equal(r1, r2)
    assert r1.size == 3
    npt.assert_allclose(r1, real_expected, atol=1e-2)

    # (x^2 + 1)(x - 2) -> -1j, 1j, 2+0j
    complex_expected = np.sort(np.array([-1.0j, 1.0j, 2.0 + 0.0j], dtype=np.complex128))
    complex_poly = Function.from_coefficients(np.poly(complex_expected))
    complex_opts = GA_Options(
        num_of_generations=80,
        data_size=100000,
        root_precision=2,
        mutation_strength=0.01,
        selection_percentile=0.5,
        find_complex=True,
        polish=False,
        deflate=True,
        seed=42,
    )
    c1 = complex_poly.get_roots(complex_opts, use_cuda=use_cuda)
    c2 = complex_poly.get_roots(complex_opts, use_cuda=use_cuda)
    assert c1.dtype == np.complex128
    assert np.array_equal(c1, c2)
    assert c1.size == 3
    def sort_key(arr: np.ndarray) -> np.ndarray:
        return arr[np.lexsort((arr.imag, np.round(arr.real, 3)))]
    npt.assert_allclose(sort_key(c1), sort_key(complex_expected), atol=2e-2)


def test_polish_and_deflate_together_is_silent_noop(quadratic_func: Function) -> None:
    """Tests polish=True with deflate=True runs cleanly with no warnings."""
    import warnings

    opts = GA_Options(
        num_of_generations=10,
        data_size=1000,
        root_precision=5,
        polish=True,
        deflate=True,
        seed=42,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roots = quadratic_func.get_roots(opts, use_cuda=False)
    assert len(caught) == 0
    assert roots.size == 2
    npt.assert_allclose(roots, np.array([-1.0 + 0.0j, 2.5 + 0.0j]), atol=1e-6)


def test_numba_deflated_kernels_pole_and_nan_guards() -> None:
    """Tests deflated Numba kernels return 0.0 on pole exclusion, inf, and nan."""
    from polysolve.kernels_cpu import (
        _calculate_ranks_complex_deflated_numba,
        _calculate_ranks_deflated_numba,
        _calculate_ranks_real_x_complex_coeffs_deflated_numba,
    )

    real_coeffs = np.array([1.0, 0.0, -1.0], dtype=np.float64)
    real_found = np.array([1.0], dtype=np.float64)
    real_sols = np.array([1.0, 1.0 + 1e-9, np.inf, np.nan, -1.0], dtype=np.float64)
    ranks = np.empty(real_sols.size, dtype=np.float64)
    _calculate_ranks_deflated_numba(real_sols, real_coeffs, 0.0, real_found, 1e-6, ranks)
    assert np.all(ranks[:4] == 0.0)
    assert np.isclose(ranks[4], 1e15)

    cplx_coeffs = np.array([1.0 + 0.0j, 0.0, 1.0 + 0.0j], dtype=np.complex128)
    cplx_found = np.array([1.0j], dtype=np.complex128)
    cplx_sols = np.array(
        [1.0j, 1.0j + 1e-9, complex(np.inf, 0.0), complex(0.0, np.nan), -1.0j],
        dtype=np.complex128,
    )
    c_ranks = np.empty(cplx_sols.size, dtype=np.float64)
    _calculate_ranks_complex_deflated_numba(
        cplx_sols, cplx_coeffs, 0.0j, cplx_found, 1e-6, c_ranks
    )
    assert np.all(c_ranks[:4] == 0.0)
    assert np.isclose(c_ranks[4], 1e15)

    rc_coeffs = np.array([1.0 + 0.0j, -2.0 - 1.0j, 2.0j], dtype=np.complex128)
    rc_found = np.array([2.0], dtype=np.float64)
    rc_sols = np.array([2.0, np.inf, np.nan, 0.0], dtype=np.float64)
    rc_ranks = np.empty(rc_sols.size, dtype=np.float64)
    _calculate_ranks_real_x_complex_coeffs_deflated_numba(
        rc_sols, rc_coeffs, 0.0j, rc_found, 1e-6, rc_ranks
    )
    assert np.all(rc_ranks[:3] == 0.0)
    assert np.isclose(rc_ranks[3], 1.0)
