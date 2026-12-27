import math

import numba


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_numba(solutions, coefficients, y_val, ranks):
    """
    A Numba-jitted, parallel function to calculate fitness.
    This replaces np.polyval and the rank calculation.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]

    # This prange will be run in parallel on all your CPU cores
    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        # Horner's method (same as np.polyval)
        ans = coefficients[0]
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]

        ans -= y_val

        if math.isinf(ans) or math.isnan(ans):
            ranks[idx] = 0.0
        else:
            ranks[idx] = 1.0 / (abs(ans) + 1e-15)


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_complex_numba(solutions, coefficients, y_val, ranks):
    """
    Parallel fitness calculation for Complex numbers on CPU.
    Solutions and Coefficients must be of type complex128.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]

    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        # Initialize with the leading coefficient
        ans = coefficients[0]

        # Horner's Method
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]

        ans -= y_val

        # Calculate rank based on Modulus (Magnitude)
        # abs(z) for a complex number returns sqrt(a^2 + b^2)
        if (
            math.isinf(ans.real)
            or math.isinf(ans.imag)
            or math.isnan(ans.real)
            or math.isnan(ans.imag)
        ):
            ranks[idx] = 0.0
        else:
            modulus = abs(ans)
            if math.isinf(modulus) or math.isnan(modulus):
                ranks[idx] = 0.0
            else:
                ranks[idx] = 1.0 / (modulus + 1e-15)


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_real_x_complex_coeffs_numba(solutions, coefficients, y_val, ranks):
    """
    Parallel fitness calculation for real candidate solutions against a
    polynomial with complex coefficients on CPU.

    Args:
        solutions: 1D float64 array of real candidate x-values.
        coefficients: 1D complex128 array of polynomial coefficients (descending power).
        y_val: complex128 scalar target value.
        ranks: Pre-allocated 1D float64 output array for inverse-residual fitness ranks.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]

    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        # Horner's method with complex coefficients evaluated at real x
        ans = coefficients[0]
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]

        ans -= y_val

        if (
            math.isinf(ans.real)
            or math.isinf(ans.imag)
            or math.isnan(ans.real)
            or math.isnan(ans.imag)
        ):
            ranks[idx] = 0.0
        else:
            modulus = abs(ans)
            if math.isinf(modulus) or math.isnan(modulus):
                ranks[idx] = 0.0
            else:
                ranks[idx] = 1.0 / (modulus + 1e-15)


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_deflated_numba(
    solutions, coefficients, y_val, found_roots, pole_eps, ranks
):
    """
    Parallel fitness calculation for real candidates using implicit Maehly
    deflation: |P(x) - y_val| / prod(|x - r_j|), excluding poles within pole_eps.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]
    num_found = found_roots.shape[0]

    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        ans = coefficients[0]
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]
        ans -= y_val

        if math.isinf(ans) or math.isnan(ans):
            ranks[idx] = 0.0
            continue

        mag = abs(ans)
        excluded = False
        for j in range(num_found):
            dist = abs(x_val - found_roots[j])
            if dist < pole_eps or math.isnan(dist):
                excluded = True
                break
            mag /= dist
            if math.isinf(mag) or math.isnan(mag):
                excluded = True
                break

        if excluded:
            ranks[idx] = 0.0
        else:
            ranks[idx] = 1.0 / (mag + 1e-15)


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_real_x_complex_coeffs_deflated_numba(
    solutions, coefficients, y_val, found_roots, pole_eps, ranks
):
    """
    Parallel fitness calculation for real candidates against a complex-coeff
    polynomial using implicit Maehly deflation with pole exclusion.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]
    num_found = found_roots.shape[0]

    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        ans = coefficients[0]
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]
        ans -= y_val

        if (
            math.isinf(ans.real)
            or math.isinf(ans.imag)
            or math.isnan(ans.real)
            or math.isnan(ans.imag)
        ):
            ranks[idx] = 0.0
            continue

        mag = abs(ans)
        if math.isinf(mag) or math.isnan(mag):
            ranks[idx] = 0.0
            continue

        excluded = False
        for j in range(num_found):
            dist = abs(x_val - found_roots[j])
            if dist < pole_eps or math.isnan(dist):
                excluded = True
                break
            mag /= dist
            if math.isinf(mag) or math.isnan(mag):
                excluded = True
                break

        if excluded:
            ranks[idx] = 0.0
        else:
            ranks[idx] = 1.0 / (mag + 1e-15)


@numba.jit(
    nopython=True,
    fastmath={'nsz', 'arcp', 'contract', 'afn', 'reassoc'},
    parallel=True,
    cache=True,
)
def _calculate_ranks_complex_deflated_numba(
    solutions, coefficients, y_val, found_roots, pole_eps, ranks
):
    """
    Parallel fitness calculation for complex candidates using implicit Maehly
    deflation: |P(z) - y_val| / prod(|z - r_j|), excluding poles within pole_eps.
    """
    num_coefficients = coefficients.shape[0]
    data_size = solutions.shape[0]
    num_found = found_roots.shape[0]

    for idx in numba.prange(data_size):
        x_val = solutions[idx]

        ans = coefficients[0]
        for i in range(1, num_coefficients):
            ans = ans * x_val + coefficients[i]
        ans -= y_val

        if (
            math.isinf(ans.real)
            or math.isinf(ans.imag)
            or math.isnan(ans.real)
            or math.isnan(ans.imag)
        ):
            ranks[idx] = 0.0
            continue

        mag = abs(ans)
        if math.isinf(mag) or math.isnan(mag):
            ranks[idx] = 0.0
            continue

        excluded = False
        for j in range(num_found):
            dist = abs(x_val - found_roots[j])
            if dist < pole_eps or math.isnan(dist):
                excluded = True
                break
            mag /= dist
            if math.isinf(mag) or math.isnan(mag):
                excluded = True
                break

        if excluded:
            ranks[idx] = 0.0
        else:
            ranks[idx] = 1.0 / (mag + 1e-15)
