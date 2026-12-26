from .function import Function
from .kernels_cuda import _CUPY_AVAILABLE
from .options import GA_Options


def main() -> None:
    """Runs an interactive console demonstration of PolySolve functionality."""
    print("--- Demonstrating Functionality ---")

    # Create a quadratic function: 2x^2 - 3x - 5
    f1 = Function(2)
    f1.set_coeffs([2, -3, -5])
    print(f"Function f1: {f1}")

    # Solve for y
    y = f1.solve_y(5)
    print(f"Value of f1 at x=5 is: {y}")  # Expected: 30

    # Find the derivative: 4x - 3
    df1 = f1.derivative()
    print(f"Derivative of f1: {df1}")

    # Find the second derivative: 4
    ddf1 = f1.nth_derivative(2)
    print(f"Second derivative of f1: {ddf1}")

    fc = Function(2, coefficients=[1, 2, 2])
    print(f"\nFunction fc: {fc}")

    # --- Root Finding ---
    # 1. Analytical solution for quadratic
    roots_analytic = f1.quadratic_solve()
    print(f"\nAnalytic roots of f1: {roots_analytic}")  # Expected: -1, 2.5
    c_roots_analytic = fc.quadratic_solve()
    print(f"Analytic roots of fc: {c_roots_analytic}")  # Expected: -1-j, -1+j

    # 2. Genetic algorithm solution
    ga_opts = GA_Options(
        num_of_generations=100,
        data_size=100000,
        root_precision=3,
        selection_percentile=0.75,
    )
    print("\nFinding real roots with Genetic Algorithm (CPU)...")
    roots_ga_cpu = f1.get_real_roots(ga_opts)
    print(f"Approximate real roots from GA (CPU): {roots_ga_cpu}")
    print("\nFinding all roots of fc with Genetic Algorithm (CPU)...")
    c_roots_ga_cpu = fc.get_roots(ga_opts)
    print(f"Approximate roots of fc from GA (CPU): {c_roots_ga_cpu}")

    # 3. CUDA accelerated genetic algorithm
    if _CUPY_AVAILABLE:
        print("\nFinding real roots with Genetic Algorithm (GPU)...")
        roots_ga_gpu = f1.get_real_roots(ga_opts, use_cuda=True)
        print(f"Approximate real roots from GA (GPU): {roots_ga_gpu}")
        print("\nFinding all roots of fc with Genetic Algorithm (GPU)...")
        c_roots_ga_gpu = fc.get_roots(ga_opts, use_cuda=True)
        print(f"Approximate roots of fc from GA (GPU): {c_roots_ga_gpu}")
    else:
        print("\nSkipping CUDA example: CuPy library not found or no compatible GPU.")

    # --- Function Arithmetic ---
    print("\n--- Function Arithmetic ---")
    f2 = Function(1)
    f2.set_coeffs([1, 10])  # x + 10
    print(f"Function f2: {f2}")

    # Addition: (2x^2 - 3x - 5) + (x + 10) = 2x^2 - 2x + 5
    f_add = f1 + f2
    print(f"f1 + f2 = {f_add}")

    # Subtraction: (2x^2 - 3x - 5) - (x + 10) = 2x^2 - 4x - 15
    f_sub = f1 - f2
    print(f"f1 - f2 = {f_sub}")

    # Multiplication: (x + 10) * 3 = 3x + 30
    f_mul = f2 * 3
    print(f"f2 * 3 = {f_mul}")

    # f3 represents 2x^2 + 3x + 1
    f3 = Function(2)
    f3.set_coeffs([2, 3, 1])
    print(f"Function f3: {f3}")

    # f4 represents 5x - 4
    f4 = Function(1)
    f4.set_coeffs([5, -4])
    print(f"Function f4: {f4}")

    # Multiply the two functions
    product_func = f3 * f4
    print(f"f3 * f4 = {product_func}")


if __name__ == "__main__":
    main()
