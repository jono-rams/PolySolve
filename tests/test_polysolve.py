import pytest
import numpy as np
import numpy.testing as npt

# Try to import cupy to check for CUDA availability
try:
    import cupy
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False

import polysolve
from polysolve import (
    Function,
    GA_Options,
    _calculate_ranks_complex_numba,
    _calculate_ranks_numba,
)

@pytest.fixture
def quadratic_func() -> Function:
    """Provides a standard quadratic function: 2x^2 - 3x - 5."""
    f = Function(largest_exponent=2)
    f.set_coeffs([2, -3, -5])
    return f

@pytest.fixture
def int_func() -> Function:
    """Provides a function for easy integral calculation."""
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
    f = Function(2)
    f.set_coeffs([2, 3, 1])
    return f

@pytest.fixture
def m_func_2() -> Function:
    f = Function(1)
    f.set_coeffs([5, -4])
    return f

@pytest.fixture
def base_func():
    f = Function(2)
    f.set_coeffs([1, 2, 3])
    return f

@pytest.fixture
def complex_func():
    f = Function(2, [1, 2, 2])
    return f

# --- Core Functionality Tests ---

def test_solve_y(quadratic_func):
    """Tests if the function correctly evaluates y for a given x."""
    assert quadratic_func.solve_y(5) == 30.0
    assert quadratic_func.solve_y(0) == -5.0
    assert quadratic_func.solve_y(-1) == 0.0

def test_derivative(quadratic_func):
    """Tests the calculation of the function's derivative."""
    derivative = quadratic_func.derivative()
    assert derivative.largest_exponent == 1
    # The derivative of 2x^2 - 3x - 5 is 4x - 3
    assert np.array_equal(derivative.coefficients, [4, -3])

def test_nth_derivative(quadratic_func):
    """Tests the calculation of the function's 2nd derivative."""
    derivative = quadratic_func.nth_derivative(2)
    assert derivative.largest_exponent == 0
    # The derivative of 2x^2 - 3x - 5 is 4x - 3
    assert np.array_equal(derivative.coefficients, [4])

def test_integral(int_func):
    """Tests the calculation of the function's integral."""
    integral = int_func.integral()
    assert integral.largest_exponent == 3
    # The integral of 2x^2 -3x - 5 is x^3 - 2x^2 - 5x
    assert np.array_equal(integral.coefficients, [1, -2, -5, 0])

def test_integral_custom_constant(int_func):
    """Tests the calculation of the function's integral with custom constant of integration."""
    integral = int_func.integral(constant_of_integration=42)
    assert integral.largest_exponent == 3
    # The integral of 2x^2 -3x - 5 is x^3 - 2x^2 - 5x
    assert np.array_equal(integral.coefficients, [1, -2, -5, 42])

def test_quadratic_solve(quadratic_func):
    """Tests the analytical quadratic solver for exact roots."""
    roots = quadratic_func.quadratic_solve()
    # Sorting ensures consistent order for comparison
    assert sorted(roots) == [-1.0, 2.5]

# --- Arithmetic Operation Tests ---

def test_addition(quadratic_func, linear_func):
    """Tests the addition of two Function objects."""
    # (2x^2 - 3x - 5) + (x + 10) = 2x^2 - 2x + 5
    result = quadratic_func + linear_func
    assert result.largest_exponent == 2
    assert np.array_equal(result.coefficients, [2, -2, 5])

def test_subtraction(quadratic_func, linear_func):
    """Tests the subtraction of two Function objects."""
    # (2x^2 - 3x - 5) - (x + 10) = 2x^2 - 4x - 15
    result = quadratic_func - linear_func
    assert result.largest_exponent == 2
    assert np.array_equal(result.coefficients, [2, -4, -15])

def test_scalar_multiplication(linear_func):
    """Tests the multiplication of a Function object by a scalar."""
    # (x + 10) * 3 = 3x + 30
    result = linear_func * 3
    assert result.largest_exponent == 1
    assert np.array_equal(result.coefficients, [3, 30])

def test_function_multiplication(m_func_1, m_func_2):
    """Tests the multiplication of two Function objects."""
    # (2x^2 + 3x + 1) * (5x -4) = 10x^3 + 7x^2 - 7x -4
    result = m_func_1 * m_func_2
    assert result.largest_exponent == 3
    assert np.array_equal(result.coefficients, [10, 7, -7, -4])

def test_equality(base_func):
    """Tests the __eq__ method for the Function class."""
    
    # 1. Test for equality with a new, identical object
    f_identical = Function(2)
    f_identical.set_coeffs([1, 2, 3])
    assert base_func == f_identical

    # 2. Test for inequality (different coefficients)
    f_different = Function(2)
    f_different.set_coeffs([1, 9, 3])
    assert base_func != f_different

    # 3. Test for inequality (different degree)
    f_diff_degree = Function(1)
    f_diff_degree.set_coeffs([1, 2])
    assert base_func != f_diff_degree

    # 4. Test against a different type
    assert base_func != "some_string"
    assert base_func != 123

    # 5. Test against an uninitialized Function
    f_uninitialized = Function(2)
    assert base_func != f_uninitialized

# --- Genetic Algorithm Root-Finding Tests ---

def test_get_real_roots_numpy(quadratic_func):
    """
    Tests that the NumPy-based genetic algorithm approximates the roots correctly.
    """
    # Using more generations for higher accuracy in testing
    ga_opts = GA_Options(num_of_generations=100, data_size=500000, selection_percentile=0.66, root_precision=2)
    
    roots = quadratic_func.get_real_roots(ga_opts, use_cuda=False)
    
    # Check if the algorithm found values close to the two known roots.
    # We don't know which order they'll be in, so we check for presence.
    expected_roots = np.array([-1.0, 2.5])
    
    npt.assert_allclose(np.sort(roots), np.sort(expected_roots), atol=1e-2)


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy is not installed, skipping CUDA test.")
def test_get_real_roots_cuda(quadratic_func):
    """
    Tests that the CUDA-based genetic algorithm approximates the roots correctly.
    This test implicitly verifies that the CUDA kernel is functioning.
    It will be skipped automatically if CuPy is not available.
    """
    
    ga_opts = GA_Options(num_of_generations=100, data_size=500000, selection_percentile=0.66, root_precision=2)
    
    roots = quadratic_func.get_real_roots(ga_opts, use_cuda=True)
    
    expected_roots = np.array([-1.0, 2.5])
    
    # Verify that the CUDA implementation also finds the correct roots within tolerance.
    npt.assert_allclose(np.sort(roots), np.sort(expected_roots), atol=1e-2)

def test_get_roots_numpy(complex_func):
    """
    Tests that the NumPy-based genetic algorithm approximates the roots correctly.
    """
    # Using more generations for higher accuracy in testing
    ga_opts = GA_Options(num_of_generations=100, data_size=500000, selection_percentile=0.66, root_precision=2)
    
    roots = complex_func.get_roots(ga_opts, use_cuda=False)
    
    # Check if the algorithm found values close to the two known roots.
    # We don't know which order they'll be in, so we check for presence.
    expected_roots = np.array([-1.0-1.j, -1.0+1.j])
    
    npt.assert_allclose(np.sort(roots), np.sort(expected_roots), atol=1e-2)


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy is not installed, skipping CUDA test.")
def test_get_roots_cuda(complex_func):
    """
    Tests that the CUDA-based genetic algorithm approximates the roots correctly.
    This test implicitly verifies that the CUDA kernel is functioning.
    It will be skipped automatically if CuPy is not available.
    """
    
    ga_opts = GA_Options(num_of_generations=100, data_size=500000, selection_percentile=0.66, root_precision=2)
    
    roots = complex_func.get_roots(ga_opts, use_cuda=True)
    
    expected_roots = np.array([-1.0-1.j, -1+1.j])
    
    # Verify that the CUDA implementation also finds the correct roots within tolerance.
    npt.assert_allclose(np.sort(roots), np.sort(expected_roots), atol=1e-2)


# --- GA_Options Validation & Warning Tests ---


def test_ga_options_ratio_validation() -> None:
    """Tests that GA_Options rejects ratios summing above 1.0 or negative values."""
    with pytest.raises(ValueError, match="sum of elite_ratio"):
        GA_Options(elite_ratio=0.5, crossover_ratio=0.4, mutation_ratio=0.2)

    with pytest.raises(ValueError, match="cannot be negative"):
        GA_Options(elite_ratio=-0.1)
    with pytest.raises(ValueError, match="cannot be negative"):
        GA_Options(crossover_ratio=-0.1)
    with pytest.raises(ValueError, match="cannot be negative"):
        GA_Options(mutation_ratio=-0.1)


def test_ga_options_percentile_and_blend_validation() -> None:
    """Tests that GA_Options validates selection_percentile and blend_alpha bounds."""
    with pytest.raises(ValueError, match="selection_percentile"):
        GA_Options(selection_percentile=0.0)
    with pytest.raises(ValueError, match="selection_percentile"):
        GA_Options(selection_percentile=1.5)
    with pytest.raises(ValueError, match="blend_alpha"):
        GA_Options(blend_alpha=-0.1)


def test_ga_options_warnings() -> None:
    """Tests precision UserWarning and deprecated range DeprecationWarning."""
    with pytest.warns(UserWarning, match="root_precision=16"):
        GA_Options(root_precision=16)

    with pytest.warns(DeprecationWarning, match="deprecated"):
        GA_Options(min_range=-10.0)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        GA_Options(max_range=10.0)


# --- Function Initialization, String Reps & Uninitialized Guards ---


def test_function_initialization_and_properties() -> None:
    """Tests inline initialization, degree properties, and invalid inputs."""
    func = Function(2, [1, 2, 3])
    assert func.largest_exponent == 2
    assert func.degree == 2

    with pytest.raises(ValueError, match="requires 3 coefficients"):
        Function(2, [1, 2])

    with pytest.raises(ValueError, match="cannot be 0"):
        Function(2, [0, 1, 2])


def test_function_string_representations(quadratic_func: Function) -> None:
    """Tests __str__ and __repr__ for uninitialized and initialized Functions."""
    uninit = Function(2)
    assert str(uninit) == "Uninitialized Function"
    assert "Function(str=" in repr(quadratic_func)


def test_uninitialized_function_raises_runtime_error(quadratic_func: Function) -> None:
    """Tests that all operations on an uninitialized Function raise RuntimeError."""
    uninit = Function(2)
    ops = [
        lambda: uninit.solve_y(1.0),
        lambda: uninit.derivative(),
        lambda: uninit.nth_derivative(1),
        lambda: uninit.integral(),
        lambda: uninit.quadratic_solve(),
        lambda: uninit.get_roots(),
        lambda: uninit.get_real_roots(),
        lambda: uninit.solve_x(0.0),
        lambda: uninit + quadratic_func,
        lambda: uninit - quadratic_func,
        lambda: uninit * 2,
        lambda: uninit.__imul__(2),
    ]
    for op in ops:
        with pytest.raises(RuntimeError, match="not fully initialized"):
            op()


# --- Calculus & Degree-0 Edge Cases ---


def test_degree_zero_derivative_and_differential(quadratic_func: Function) -> None:
    """Tests constant derivative and deprecated differential() behavior."""
    const = Function(0, [5])
    deriv = const.derivative()
    assert deriv.degree == 0
    assert np.array_equal(deriv.coefficients, [0])

    with pytest.warns(DeprecationWarning, match="renamed"):
        with pytest.raises(ValueError, match="Cannot differentiate a constant"):
            const.differential()

    with pytest.warns(DeprecationWarning, match="renamed"):
        assert quadratic_func.differential() == quadratic_func.derivative()


def test_nth_derivative_edge_cases(quadratic_func: Function) -> None:
    """Tests nth_derivative validation and orders exceeding polynomial degree."""
    for bad_n in (0, -1, 1.5):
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


# --- Arithmetic & Complex Scalar Edge Cases ---


def test_complex_scalar_multiplication() -> None:
    """Tests left and right multiplication by a complex scalar."""
    func = Function(1, [1, 2])
    expected = np.array([1 + 2j, 2 + 4j], dtype=np.complex128)

    res_left = func * (1 + 2j)
    res_right = (1 + 2j) * func

    assert res_left.coefficients.dtype == np.complex128
    assert res_right.coefficients.dtype == np.complex128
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


def test_invalid_multiplication_operands_raise_type_error(linear_func: Function) -> None:
    """Tests that multiplying by unsupported types raises TypeError."""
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


# --- solve_x Nonzero y_val, Warnings, Empty Results & CUDA Fallback ---


def test_solve_x_nonzero_y_val(quadratic_func: Function) -> None:
    """Tests solve_x finds x where 2x^2 - 3x - 5 == 30 (x = -3.5, 5.0)."""
    ga_opts = GA_Options(
        num_of_generations=80,
        data_size=200000,
        root_precision=2,
        find_complex=False,
    )
    roots = quadratic_func.solve_x(30.0, ga_opts, use_cuda=False)
    npt.assert_allclose(np.sort(roots), np.array([-3.5, 5.0]), atol=1e-2)


def test_solve_x_complex_y_warns_when_find_complex_false(
    quadratic_func: Function,
) -> None:
    """Tests that complex y_val warns when find_complex is False."""
    ga_opts = GA_Options(num_of_generations=2, data_size=100, find_complex=False)
    with pytest.warns(UserWarning, match="imaginary part"):
        quadratic_func.solve_x(1.0 + 2.0j, ga_opts, use_cuda=False)


def test_get_real_roots_empty_when_no_real_roots() -> None:
    """Tests empty array return when a polynomial has no real roots."""
    no_real = Function(2, [1, 0, 1])
    ga_opts = GA_Options(num_of_generations=5, data_size=1000, root_precision=5)
    roots = no_real.get_real_roots(ga_opts, use_cuda=False)
    assert roots.size == 0


def test_cuda_fallback_when_cupy_unavailable(
    monkeypatch: pytest.MonkeyPatch, quadratic_func: Function
) -> None:
    """Tests CPU fallback and UserWarning when CuPy is unavailable."""
    monkeypatch.setattr(polysolve, "_CUPY_AVAILABLE", False)
    calls: list[str] = []

    def fake_real(y_val: float, options: GA_Options) -> np.ndarray:
        calls.append("real")
        return np.array([])

    def fake_complex(y_val: complex, options: GA_Options) -> np.ndarray:
        calls.append("complex")
        return np.array([])

    monkeypatch.setattr(quadratic_func, "_solve_x_numpy", fake_real)
    monkeypatch.setattr(quadratic_func, "_solve_complex_numpy", fake_complex)
    small_opts = GA_Options(num_of_generations=1, data_size=100)

    with pytest.warns(UserWarning, match="CuPy is not installed"):
        quadratic_func.get_real_roots(small_opts, use_cuda=True)

    with pytest.warns(UserWarning, match="CuPy is not installed"):
        quadratic_func.get_roots(small_opts, use_cuda=True)

    assert calls == ["real", "complex"]


# --- Optional Deterministic Seeding Tests ---


def test_ga_options_seed_default_and_validation() -> None:
    """Tests that GA_Options.seed defaults to None and validates integer bounds."""
    assert GA_Options().seed is None
    assert GA_Options(seed=0).seed == 0
    assert GA_Options(seed=42).seed == 42

    for bad_seed in (-1, True, 1.5, "42"):
        with pytest.raises(ValueError, match="non-negative integer or None"):
            GA_Options(seed=bad_seed)  # type: ignore[arg-type]


def test_ga_seed_reproducibility_numpy(
    quadratic_func: Function, complex_func: Function
) -> None:
    """Tests deterministic CPU root-finding when GA_Options.seed is specified."""
    ga_opts = GA_Options(
        num_of_generations=25, data_size=20000, root_precision=2, seed=42
    )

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


@pytest.mark.skipif(not _CUPY_AVAILABLE, reason="CuPy is not installed, skipping CUDA test.")
def test_ga_seed_reproducibility_cuda(
    quadratic_func: Function, complex_func: Function
) -> None:
    """Tests deterministic CUDA root-finding when GA_Options.seed is specified."""
    ga_opts = GA_Options(
        num_of_generations=25, data_size=20000, root_precision=2, seed=42
    )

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

