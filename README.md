<p align="center">
  <img src="https://i.ibb.co/N22Gx6xq/Poly-Solve-Logo.png" alt="polysolve Logo" width="256">
</p>

[![PyPI version](https://img.shields.io/pypi/v/polysolve.svg)](https://pypi.org/project/polysolve/)
[![PyPI pyversions](https://img.shields.io/pypi/pyversions/polysolve.svg)](https://pypi.org/project/polysolve/)

A Python library for representing, manipulating, and solving polynomial equations with machine-precision numerical stability. Combines a Numba-accelerated CPU / CUDA GPU genetic algorithm with **overflow-safe Aberth-Ehrlich refinement** (and optional **implicit Maehly deflation** for pure-GA runs) to achieve **100% root recall** verified up to degree 400 and outperform `numpy.roots` on ill-conditioned polynomials.

---

## Key Features

* **Numerically Stable Hybrid Solver**: Pairs global GA search (Numba CPU or CUDA GPU) with simultaneous **overflow-safe Aberth-Ehrlich refinement** using exact zero deflation and reciprocal evaluation $Q(w) = w^n P(1/w)$ for $|z| > 1$. Scale-invariant normalization handles extreme dynamic ranges (`1e-12..1e12`) without overflow or precision collapse.
* **100% Real & Complex Root Recall**: Finds all real and complex roots across high-degree polynomials (verified through degree 400, Wilkinson-15, and Chebyshev $T_{40}$) with 1-to-1 real-line Newton/Gauss-Newton snapping and tolerance-based clustering.
* **Opt-In Pure-GA Implicit Deflation**: Set `polish=False, deflate=True` to run iterative pure-GA rounds with **implicit Maehly deflation** ($|P(x) - y| / \prod |x - r_j|$) on CPU or CUDA without mutating polynomial coefficients.
* **Complex Number Support**: Fully supports complex coefficients and finding roots in the complex plane—plus evaluating complex-coefficient polynomials along the real line via `get_real_roots()`.
* **Numba Accelerated CPU & Optional CUDA GPU**: JIT-compiled with Numba out of the box, with cached CUDA raw kernels (dynamic shared memory + global fallback) delivering **6×–11× GPU speedup** at large population sizes.
* **Create and Manipulate Polynomials**: Define polynomials in descending order (`Function([2, -3, -5])`, `Function.from_coefficients(...)`, or `Function(largest_exponent=2)` + `set_coeffs(...)`), with read-only `.coefficients`, descending `__str__`, reconstructible `__repr__`, `+`, `-`, `*`, unary negation (`-f`), integer powers (`f ** 2`), scalar shifts (`f + 5`), and direct evaluation (`f(5)`).
* **Analytical Solvers**: Includes a cancellation-safe exact quadratic solver (`quadratic_solve`) using Vieta's formula.
* **Modern Python API & Typing**: Full PEP 561 type hints (`py.typed`), `GAOptions` alias, `polysolve.__version__`, and Python 3.10–3.14 support.

---

## Installation

Install the base package from PyPI:

```bash
pip install polysolve
```

### CUDA Acceleration

To enable GPU acceleration, install the extra that matches your installed NVIDIA CUDA Toolkit version. This provides a significant speedup for the genetic algorithm.

**For CUDA 12.x users:**
```bash
pip install polysolve[cuda12]
```

---

## Quick Start

Here is a simple example of how to define a quadratic function, find its properties, and solve for its roots.

```python
import polysolve
from polysolve import Function, GA_Options, GAOptions  # GAOptions is an alias for GA_Options

print(f"polysolve version: {polysolve.__version__}")
# > polysolve version: 1.0.0

# 1. Define the function f(x) = 2x^2 - 3x - 5
#    Coefficients are in descending power order and can be integers, floats, or complex numbers.
f1 = Function([2, -3, -5])

# Alternative ways to construct the same polynomial:
f1_alt = Function.from_coefficients([2, -3, -5])
f2 = Function(largest_exponent=2)
f2.set_coeffs([3, -4, -5])

print(f"Function f1: {f1}")
# > Function f1: 2x^2 - 3x - 5

# 2. Solve for y at a given x (solve_y or calling the function directly)
y_val = f1.solve_y(5)
print(f"Value of f1 at x=5 is: {y_val}")
# > Value of f1 at x=5 is: 30.0
print(f"f1(5) = {f1(5)}")
# > f1(5) = 30.0

# 3. Polynomial operators: unary negation, powers, and scalar arithmetic
print(f"-f1: {-f1}")
# > -f1: -2x^2 + 3x + 5
print(f"f1 + 5: {f1 + 5}")
# > f1 + 5: 2x^2 - 3x
print(f"f1 ** 2: {f1 ** 2}")
# > f1 ** 2: 4x^4 - 12x^3 - 11x^2 + 30x + 25

# 4. Get the derivative: 4x - 3
df1 = f1.derivative()
print(f"Derivative of f1: {df1}")
# > Derivative of f1: 4x - 3

# 5. Get the 2nd derivative: 4
ddf1 = f1.nth_derivative(2)
print(f"2nd Derivative of f1: {ddf1}")
# > 2nd Derivative of f1: 4

# 6. Find the integral: x^3 - 2x^2 - 5x
igl = f2.integral()
print(f"Integral of f2: {igl}")
# > Integral of f2: x^3 - 2x^2 - 5x

# 7. Find the integral with custom constant of integration: x^3 - 2x^2 - 5x + 2
igl = f2.integral(constant_of_integration=2)
print(f"Integral of f2: {igl}")
# > Integral of f2: x^3 - 2x^2 - 5x + 2

# 8. Find roots analytically using the quadratic formula
#    This is exact and fast for degree-2 polynomials.
roots_analytic = f1.quadratic_solve()
print(f"Analytic roots: {sorted(roots_analytic)}")
# > Analytic roots: [np.float64(-1.0), np.float64(2.5)]

# 9. Find REAL roots with the hybrid solver (Numba CPU)
ga_opts = GAOptions(num_of_generations=20)
roots_ga = f1.get_real_roots(ga_opts, use_cuda=False)
print(f"Approximate real roots: {roots_ga[:2]}")
# > Approximate real roots: [-1.   2.5]

# 10. Find ALL roots (Real + Complex)
#     Use get_roots() to search the complex plane.
f_complex = Function([1, 0, 1])  # x^2 + 1
roots_all = f_complex.get_roots(ga_opts)
print(f"Approximate complex roots: {roots_all}")
# > Approximate complex roots: [0.-1.j 0.+1.j]

# If you installed a CUDA extra, you can run it on the GPU:
# roots_ga_gpu = f1.get_real_roots(ga_opts, use_cuda=True)
# print(f"Approximate roots from GA (GPU): {roots_ga_gpu[:2]}")
```

---

## Tuning the Genetic Algorithm

The `GA_Options` class (also exported as `GAOptions`) gives you fine-grained control over the genetic algorithm's performance, letting you trade speed for accuracy.

The default options are balanced, but for very complex polynomials, you may want a more exhaustive search.

```python
from polysolve import GA_Options

# Create a config for a deep search, optimized for finding
# *all* roots (real and complex, even if they are far apart).
ga_robust_search = GA_Options(
    num_of_generations=50,  # Run for more generations (default: 25)
    data_size=500000,       # Use a larger population

    # --- Key Tuning Parameters for Multi-Root Finding ---

    # Widen the parent pool to 75% to keep more "niches"
    # (solution-clouds around different roots) alive.
    selection_percentile=0.75,

    # Increase the crossover blend factor to 0.75.
    # This allows new solutions to be created further
    # away from their parents, increasing exploration.
    blend_alpha=0.75,

    # Enable complex root finding (default is True)
    find_complex=True,

    # Local Aberth-Ehrlich / Newton refinement after the GA (default is True).
    # Set to False for pure-GA benchmarking without polishing.
    polish=True,

    # Opt-in implicit Maehly deflation for pure-GA mode (default is False).
    # Only active when polish=False; silently treated as a no-op when polish=True.
    deflate=False,

    # Optional non-negative integer RNG seed for reproducible runs
    # (default is None / unseeded).
    seed=42,
)

# Use get_roots() when find_complex=True (or get_real_roots() when find_complex=False)
roots = f1.get_roots(ga_robust_search)
```

For a full breakdown of all parameters, including `crossover_ratio`, `mutation_strength`, and more, please see [the full GA_Options API Documentation](https://polysolve.jono-rams.work/docs/ga-options-api).

---

## Benchmarks vs. `numpy.roots`

Measured on **Windows 11 · Python 3.12 · NVIDIA GeForce RTX 4060 Ti** (`NumPy 2.5.3`, `Numba 0.67.0`, `CuPy 13.6.0`) using overflow-safe **Bini relative backward error** $\eta(z) = |P(z)| / \sum |c_k| |z|^{n-k}$ (lower is better):

| Benchmark Case | `np.roots` Berr | PolySolve v1.0 Berr | Improvement | Recall |
| :--- | ---: | ---: | ---: | :---: |
| Real Coefficients (deg 100, 5× avg) | `4.50e-15` | `1.51e-16` | **~30× better** | 100% |
| Complex Coefficients (deg 100, 5× avg) | `6.85e-15` | `1.75e-16` | **~39× better** | 100% |
| Extreme Scaling (deg 400, 3× avg) | `1.58e-14` | `2.42e-16` | **~65× better** | 100% |
| Wilkinson-15 (real roots) | `7.94e-17` | `2.14e-17` | **3.7× better** | 15/15 |
| Chebyshev $T_{40}$ (deg 40) | `3.84e-13` | `2.20e-17` | **17,439× better** | 40/40 |
| Tiny Leading $c_0=10^{-12}$ (deg 30) | `1.16e-10` | `9.22e-17` | **1.26×10⁶× better** | 30/30 |
| Wide Scale $10^{-12}\text{..}10^{12}$ (deg 6) | `6.90e-09` | `2.92e-17` | **2.36×10⁸× better** | 6/6 |

At large GA population sizes (`500,000`), CUDA delivers **6×–11× speedup** over PolySolve's Numba CPU backend. Note that `PolySolve_Technical_Paper.pdf` and `PolySolve_Complex_Technical_Paper.pdf` archive the earlier `v0.x` pure-GA formulations prior to the `v1.0.0` hybrid Aberth-Ehrlich solver.

---

## Upgrading from v0.9.x to v1.0.0

* **Breaking:** Removed deprecated `GA_Options.min_range`, `GA_Options.max_range`, and `Function.differential()` (use `derivative()` instead).
* **Breaking:** `Function.coefficients` is now a read-only array view so it cannot desync from the internal polynomial representation.
* **Formatting:** `Function.__str__()` now prints in descending order matching the README and constructor (`2x^2 - 3x - 5`), and `repr()` is reconstructible (`Function(2, [2.0, -3.0, -5.0])`).
* **New APIs:** `Function([2, -3, -5])`, `Function.from_coefficients(...)`, `GAOptions` alias, `polysolve.__version__`, `GA_Options.polish` (default `True`), `GA_Options.deflate` (default `False`), `f(x)`, `-f`, `+f`, `f ** n`, and scalar `+`/`-`.

---

## Development & Testing Environment

This project supports **Python 3.10–3.14** and is automatically tested across **Python 3.10, 3.12, and 3.14** against a specific set of dependencies to ensure stability. Our Continuous Integration (CI) pipeline runs both a CPU-only check suite (`ruff`, `mypy`, and `pytest`) and GPU CUDA tests using **CUDA 12.5** on **Ubuntu 24.04**.

To run the local verification checks:

```bash
ruff check src tests
mypy src
pytest
```

While the code may work on other configurations, all contributions must pass the automated tests in our reference environment. For detailed information on how to replicate the testing environment, please see our [**Contributing Guide**](CONTRIBUTING.md).

## Contributing

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)
[![GitHub issues](https://img.shields.io/github/issues/jono-rams/PolySolve.svg?style=flat-square)](https://github.com/jono-rams/PolySolve/issues)
[![GitHub pull requests](https://img.shields.io/github/issues-pr/jono-rams/PolySolve.svg?style=flat-square)](https://github.com/jono-rams/PolySolve/pulls)

Contributions are welcome! Whether it's a bug report, a feature request, or a pull request, please feel free to get involved.

Please read our `CONTRIBUTING.md` file for details on our code of conduct and the process for submitting pull requests.

## Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://jono-rams.work"><img src="https://avatars.githubusercontent.com/u/29872001?v=4?s=100" width="100px;" alt="Jonathan Rampersad"/><br /><sub><b>Jonathan Rampersad</b></sub></a><br /><a href="https://github.com/jono-rams/PolySolve/commits?author=jono-rams" title="Maintenance">🚧</a> <a href="https://github.com/jono-rams/PolySolve/commits?author=jono-rams" title="Code">💻</a> <a href="https://github.com/jono-rams/PolySolve/commits?author=jono-rams" title="Documentation">📖</a> <a href="#infra-jono-rams" title="Infrastructure (Hosting, Build-Tools, etc)">🚇</a></td>
    </tr>
  </tbody>
  <tfoot>
    <tr>
      <td align="center" size="13px" colspan="7">
        <img src="https://raw.githubusercontent.com/all-contributors/all-contributors-cli/1b8533af435da9854653492b1327a23a4dbd0a10/assets/logo-small.svg">
          <a href="https://all-contributors.js.org/docs/en/bot/usage">Add your contributions</a>
        </img>
      </td>
    </tr>
  </tfoot>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.
