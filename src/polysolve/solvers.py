from typing import Union
import warnings
import numpy as np

from .kernels_cpu import _calculate_ranks_complex_numba, _calculate_ranks_numba
from .kernels_cuda import (
    _FITNESS_KERNEL_COMPLEX,
    _FITNESS_KERNEL_COMPLEX_DYNAMIC,
    _FITNESS_KERNEL_FLOAT,
    _FITNESS_KERNEL_FLOAT_DYNAMIC,
    cupy,
)
from .options import GA_Options


def _get_cauchy_bound(
    coeffs: np.ndarray, y_val: Union[float, complex] = 0.0
) -> float:
    """
    Calculates Cauchy's bound for the roots of P(x) - y_val = 0.
    This provides a radius R such that all roots (real and complex)
    have an absolute value less than or equal to R.

    R = 1 + max(|c_n-1/c_n|, |c_n-2/c_n|, ..., |(c_0 - y_val)/c_n|)
    Where c_n is the leading coefficient (coeffs[0]).
    """
    if len(coeffs) <= 1:
        return 1000.0

    shifted_tail = coeffs[1:].astype(
        np.result_type(coeffs.dtype, type(y_val)), copy=True
    )
    shifted_tail[-1] = shifted_tail[-1] - y_val

    normalized_coeffs = np.abs(shifted_tail / coeffs[0])
    return float(1.0 + np.max(normalized_coeffs))


def solve_x_numpy(
    coefficients: np.ndarray, y_val: float, options: GA_Options
) -> np.ndarray:
    """Real-valued genetic algorithm solver using NumPy and Numba (CPU)."""
    elite_ratio = options.elite_ratio
    crossover_ratio = options.crossover_ratio
    mutation_ratio = options.mutation_ratio

    data_size = options.data_size

    elite_size = int(data_size * elite_ratio)
    crossover_size = int(data_size * crossover_ratio)
    mutation_size = int(data_size * mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    # Pre-calculate indices for slicing the destination array
    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound

    rng = np.random.default_rng(options.seed)

    # Create initial random solutions
    src_solutions = rng.uniform(min_r, max_r, data_size)
    dst_solutions = np.empty(data_size, dtype=np.float64)

    # Pre-allocate ranks array
    ranks = np.empty(data_size, dtype=np.float64)

    for _ in range(options.num_of_generations):
        # Calculate fitness for all solutions (vectorized)
        _calculate_ranks_numba(src_solutions, coefficients, y_val, ranks)

        parent_pool_size = int(data_size * options.selection_percentile)

        # 1. Get indices for the elite solutions (O(N) operation)
        #    We find the 'elite_size'-th largest element.
        elite_indices = np.argpartition(-ranks, elite_size)[:elite_size]

        # 2. Get indices for the parent pool (O(N) operation)
        #    We find the 'parent_pool_size'-th largest element.
        parent_pool_indices = np.argpartition(-ranks, parent_pool_size)[:parent_pool_size]

        # --- Create the next generation ---

        # 1. Elitism: Keep the best solutions as-is
        dst_solutions[:elite_size] = src_solutions[elite_indices]

        # 2. Crossover: Breed two parents to create a child
        # Select from the fitter PARENT POOL
        parents1 = src_solutions[rng.choice(parent_pool_indices, crossover_size)]
        parents2 = src_solutions[rng.choice(parent_pool_indices, crossover_size)]

        # Blend Crossover (BLX-alpha)
        alpha = options.blend_alpha

        # Find min/max for all parent pairs
        p_min = np.minimum(parents1, parents2)
        p_max = np.maximum(parents1, parents2)

        # Calculate range (I)
        parent_range = p_max - p_min

        # Calculate new min/max for the expanded range
        new_min = p_min - (alpha * parent_range)
        new_max = p_max + (alpha * parent_range)

        # Create a new random child within the expanded range
        dst_solutions[idx_elite_end:idx_cross_end] = rng.uniform(new_min, new_max)

        # 3. Mutation:
        # Select from the full list (indices 0 to data_size-1)
        mutation_candidates = src_solutions[rng.integers(0, data_size, mutation_size)]

        # Use mutation_strength
        noise = rng.normal(0, options.mutation_strength, mutation_size)
        dst_solutions[idx_cross_end:idx_mut_end] = mutation_candidates * (1.0 + noise)

        # 4. New Randoms: Add new blood to prevent getting stuck
        dst_solutions[idx_mut_end:] = rng.uniform(min_r, max_r, random_size)

        # Assemble the new generation
        src_solutions, dst_solutions = dst_solutions, src_solutions

    # --- Final Step: Return the best results ---
    # After all generations, do one last ranking to find the best solutions
    _calculate_ranks_numba(src_solutions, coefficients, y_val, ranks)

    # 1. Define quality based on the user's desired precision
    #    (e.g., precision=5 -> rank > 1e6, precision=8 -> rank > 1e9)
    #    We add +1 for a buffer, ensuring we only get high-quality roots.
    quality_threshold = 10 ** (options.root_precision + 1)

    # 2. Get all solutions that meet this quality threshold
    high_quality_solutions = src_solutions[ranks > quality_threshold]

    if high_quality_solutions.size == 0:
        # No roots found that meet the quality, return empty
        return np.array([])

    # 3. Cluster these high-quality solutions by rounding
    rounded_solutions = np.round(high_quality_solutions, options.root_precision)

    # 4. Return only the unique roots
    unique_roots = np.unique(rounded_solutions)

    return np.sort(unique_roots)


def solve_complex_numpy(
    coefficients: np.ndarray, y_val: complex, options: GA_Options
) -> np.ndarray:
    """Complex-plane genetic algorithm solver using NumPy and Numba (CPU)."""
    elite_ratio = options.elite_ratio
    crossover_ratio = options.crossover_ratio
    mutation_ratio = options.mutation_ratio

    data_size = options.data_size

    elite_size = int(data_size * elite_ratio)
    crossover_size = int(data_size * crossover_ratio)
    mutation_size = int(data_size * mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    # Pre-calculate indices for slicing the destination array
    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound

    rng = np.random.default_rng(options.seed)

    # 3. Initialize Population (Complex128)
    real_part = rng.uniform(min_r, max_r, data_size)
    imag_part = rng.uniform(min_r, max_r, data_size)
    src_solutions = real_part + 1j * imag_part

    dst_solutions = np.empty(data_size, dtype=np.complex128)

    # Cast coefficients to complex128 for Numba compatibility
    coeffs_complex = coefficients.astype(np.complex128)
    ranks = np.empty(data_size, dtype=np.float64)

    for _ in range(options.num_of_generations):
        # Calculate fitness for all solutions (vectorized)
        _calculate_ranks_complex_numba(src_solutions, coeffs_complex, y_val, ranks)

        parent_pool_size = int(data_size * options.selection_percentile)

        # 1. Get indices for the elite solutions (O(N) operation)
        #    We find the 'elite_size'-th largest element.
        elite_indices = np.argpartition(-ranks, elite_size)[:elite_size]

        # 2. Get indices for the parent pool (O(N) operation)
        #    We find the 'parent_pool_size'-th largest element.
        parent_pool_indices = np.argpartition(-ranks, parent_pool_size)[:parent_pool_size]

        # --- Create the next generation ---

        # 1. Elitism: Keep the best solutions as-is
        dst_solutions[:elite_size] = src_solutions[elite_indices]

        # 2. Crossover: Breed two parents to create a child
        # Select from the fitter PARENT POOL
        p1 = src_solutions[rng.choice(parent_pool_indices, crossover_size)]
        p2 = src_solutions[rng.choice(parent_pool_indices, crossover_size)]

        # Calculate difference vectors
        diff_real = p2.real - p1.real
        diff_imag = p2.imag - p1.imag

        alpha = options.blend_alpha

        # Generate independant weights for Real and Imaginary parts
        # This creates a 2D search area instead of a 1D
        u_real = rng.uniform(-alpha, 1.0 + alpha, crossover_size)
        u_imag = rng.uniform(-alpha, 1.0 + alpha, crossover_size)

        child_real = p1.real + (u_real * diff_real)
        child_imag = p1.imag + (u_imag * diff_imag)

        dst_solutions[idx_elite_end:idx_cross_end] = child_real + 1j * child_imag

        # 3. Mutation:
        # Select from the full list (indices 0 to data_size-1)
        mut_candidates = src_solutions[rng.integers(0, data_size, mutation_size)]

        noise_real = rng.normal(0, options.mutation_strength, mutation_size)
        noise_imag = rng.normal(0, options.mutation_strength, mutation_size)

        dst_solutions[idx_cross_end:idx_mut_end] = (
            mut_candidates.real * (1.0 + noise_real)
        ) + 1j * (mut_candidates.imag * (1.0 + noise_imag))

        # 4. New Randoms: Add new blood to prevent getting stuck
        rand_real = rng.uniform(min_r, max_r, random_size)
        rand_imag = rng.uniform(min_r, max_r, random_size)
        dst_solutions[idx_mut_end:] = rand_real + 1j * rand_imag

        # Assemble the new generation
        src_solutions, dst_solutions = dst_solutions, src_solutions

    # 5. Final Ranking & Clustering
    _calculate_ranks_complex_numba(src_solutions, coeffs_complex, y_val, ranks)
    quality_threshold = 10 ** (options.root_precision + 1)
    high_quality_solutions = src_solutions[ranks > quality_threshold]

    if high_quality_solutions.size == 0:
        return np.array([])

    # Rounding complex numbers: round real and imag separately
    rounded_real = np.round(high_quality_solutions.real, options.root_precision)
    rounded_imag = np.round(high_quality_solutions.imag, options.root_precision)

    return np.sort(np.unique(rounded_real + 1j * rounded_imag))


def solve_x_cuda(
    coefficients: np.ndarray, y_val: float, options: GA_Options
) -> np.ndarray:
    """Real-valued genetic algorithm solver using CuPy (GPU/CUDA)."""
    elite_ratio = options.elite_ratio
    crossover_ratio = options.crossover_ratio
    mutation_ratio = options.mutation_ratio

    data_size = options.data_size

    elite_size = int(data_size * elite_ratio)
    crossover_size = int(data_size * crossover_ratio)
    mutation_size = int(data_size * mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound

    rng = (
        cupy.random.RandomState(options.seed)
        if options.seed is not None
        else cupy.random
    )

    # Create initial random solutions on the GPU
    d_src_solutions = rng.uniform(
        min_r, max_r, data_size, dtype=cupy.float64
    )

    d_dst_solutions = cupy.empty(data_size, dtype=cupy.float64)

    d_ranks = cupy.empty(data_size, dtype=cupy.float64)

    d_coefficients = cupy.array(coefficients, dtype=cupy.float64)

    # Calculate Shared Memory Size
    num_coeffs = len(coefficients)
    required_shared_mem_bytes = num_coeffs * 8

    device = cupy.cuda.Device()
    max_shared_mem = device.attributes['MaxSharedMemoryPerBlock']

    use_shared_mem = True

    if required_shared_mem_bytes > max_shared_mem:
        # The polynomial is too big for the cache!
        # We must fall back to the slower Global Memory kernel to prevent a crash.
        use_shared_mem = False
        warnings.warn(
            f"Polynomial degree ({num_coeffs}) exceeds GPU Shared Memory limit "
            f"({max_shared_mem} bytes). Falling back to Global Memory (slower).",
            UserWarning,
        )

    # Kernel Setup
    if use_shared_mem:
        fitness_gpu = cupy.RawKernel(_FITNESS_KERNEL_FLOAT_DYNAMIC, 'fitness_kernel_shared')
        kwargs = {'shared_mem': required_shared_mem_bytes}
    else:
        fitness_gpu = cupy.RawKernel(_FITNESS_KERNEL_FLOAT, 'fitness_kernel')
        kwargs = {}

    threads_per_block = 512
    blocks_per_grid = (options.data_size + threads_per_block - 1) // threads_per_block

    # Indices for slicing the destination buffer
    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    for _ in range(options.num_of_generations):
        # Run the fitness kernel on the GPU
        fitness_gpu(
            (blocks_per_grid,),
            (threads_per_block,),
            (d_coefficients, d_coefficients.size, d_src_solutions, d_ranks, d_src_solutions.size, y_val),
            **kwargs,
        )

        # Sort solutions by rank on the GPU
        sorted_indices = cupy.argsort(-d_ranks)
        d_sorted_src_solutions = d_src_solutions[sorted_indices]

        # --- Create the next generation ---

        # 1. Elitism
        d_dst_solutions[:elite_size] = d_sorted_src_solutions[:elite_size]

        # 2. Crossover
        parent_pool_size = int(data_size * options.selection_percentile)
        # Select from the fitter PARENT POOL
        p1_indices = rng.randint(0, parent_pool_size, crossover_size)
        p2_indices = rng.randint(0, parent_pool_size, crossover_size)
        # Get parents directly from the sorted solutions array using the pool-sized indices
        d_p1 = d_sorted_src_solutions[p1_indices]
        d_p2 = d_sorted_src_solutions[p2_indices]

        # Blend Crossover (BLX-alpha)
        alpha = options.blend_alpha

        diff = d_p2 - d_p1
        u = rng.uniform(-alpha, 1.0 + alpha, crossover_size)

        d_dst_solutions[idx_elite_end:idx_cross_end] = d_p1 + (u * diff)

        # 3. Mutation
        # Select from the full list (indices 0 to data_size-1)
        mutation_indices = rng.randint(0, data_size, mutation_size)
        d_mutation_candidates = d_sorted_src_solutions[mutation_indices]

        # Use mutation_strength
        noise = rng.normal(0, options.mutation_strength, mutation_size)
        d_dst_solutions[idx_cross_end:idx_mut_end] = d_mutation_candidates * (1.0 + noise)

        # 4. New Randoms
        d_dst_solutions[idx_mut_end:] = rng.uniform(
            min_r, max_r, random_size, dtype=cupy.float64
        )

        # Assemble the new generation
        # d_dst becomes the new source for the next generation
        d_src_solutions, d_dst_solutions = d_dst_solutions, d_src_solutions

    # --- Final Step: Return the best results ---
    # After all generations, do one last ranking to find the best solutions
    fitness_gpu(
        (blocks_per_grid,),
        (threads_per_block,),
        (d_coefficients, d_coefficients.size, d_src_solutions, d_ranks, d_src_solutions.size, y_val),
        **kwargs,
    )

    # 1. Define quality based on the user's desired precision
    #    (e.g., precision=5 -> rank > 1e6, precision=8 -> rank > 1e9)
    #    We add +1 for a buffer, ensuring we only get high-quality roots.
    quality_threshold = 10 ** (options.root_precision + 1)

    # 2. Get all solutions that meet this quality threshold
    d_high_quality_solutions = d_src_solutions[d_ranks > quality_threshold]

    if d_high_quality_solutions.size == 0:
        return np.array([])

    # 3. Cluster these high-quality solutions on the GPU by rounding
    d_rounded_solutions = cupy.round(d_high_quality_solutions, options.root_precision)

    # 4. Get only the unique roots
    d_unique_roots = cupy.unique(d_rounded_solutions)

    # Sort the unique roots and copy back to CPU
    final_solutions_gpu = cupy.sort(d_unique_roots)
    return final_solutions_gpu.get()


def solve_complex_cuda(
    coefficients: np.ndarray, y_val: complex, options: GA_Options
) -> np.ndarray:
    """Complex-plane genetic algorithm solver using CuPy (GPU/CUDA)."""
    elite_ratio = options.elite_ratio
    crossover_ratio = options.crossover_ratio
    mutation_ratio = options.mutation_ratio

    data_size = options.data_size

    elite_size = int(data_size * elite_ratio)
    crossover_size = int(data_size * crossover_ratio)
    mutation_size = int(data_size * mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    # 1. Prepare Coefficients (Split into Real/Imag for the Kernel)
    # We pass real and imag arrays separately to avoid struct alignment issues
    coeffs = coefficients.astype(np.complex128)
    d_coeffs_real = cupy.array(coeffs.real, dtype=cupy.float64)
    d_coeffs_imag = cupy.array(coeffs.imag, dtype=cupy.float64)

    d_y_real = cupy.float64(y_val.real)
    d_y_imag = cupy.float64(y_val.imag)

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound

    rng = (
        cupy.random.RandomState(options.seed)
        if options.seed is not None
        else cupy.random
    )

    real_part = rng.uniform(min_r, max_r, data_size, dtype=cupy.float64)
    imag_part = rng.uniform(min_r, max_r, data_size, dtype=cupy.float64)
    d_src_solutions = real_part + 1j * imag_part

    d_dst_solutions = cupy.empty(data_size, dtype=cupy.complex128)
    d_ranks = cupy.empty(data_size, dtype=cupy.float64)

    # Calculate Shared Memory Size
    num_coeffs = len(coefficients)
    required_shared_mem_bytes = (num_coeffs * 8) * 2

    device = cupy.cuda.Device()
    max_shared_mem = device.attributes['MaxSharedMemoryPerBlock']

    use_shared_mem = True

    if required_shared_mem_bytes > max_shared_mem:
        # The polynomial is too big for the cache!
        # We must fall back to the slower Global Memory kernel to prevent a crash.
        use_shared_mem = False
        warnings.warn(
            f"Polynomial degree ({num_coeffs}) exceeds GPU Shared Memory limit "
            f"({max_shared_mem} bytes). Falling back to Global Memory (slower).",
            UserWarning,
        )

    # Kernel Setup
    if use_shared_mem:
        fitness_gpu = cupy.RawKernel(
            _FITNESS_KERNEL_COMPLEX_DYNAMIC, 'fitness_kernel_complex_shared'
        )
        kwargs = {'shared_mem': required_shared_mem_bytes}
    else:
        fitness_gpu = cupy.RawKernel(_FITNESS_KERNEL_COMPLEX, 'fitness_kernel_complex')
        kwargs = {}

    threads_per_block = 512
    blocks_per_grid = (options.data_size + threads_per_block - 1) // threads_per_block

    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    for _ in range(options.num_of_generations):
        d_real_cont = cupy.ascontiguousarray(d_src_solutions.real)
        d_imag_cont = cupy.ascontiguousarray(d_src_solutions.imag)

        fitness_gpu(
            (blocks_per_grid,),
            (threads_per_block,),
            (
                d_coeffs_real,
                d_coeffs_imag,
                d_coeffs_real.size,
                d_real_cont,
                d_imag_cont,
                d_ranks,
                data_size,
                d_y_real,
                d_y_imag,
            ),
            **kwargs,
        )

        # Sort (using d_ranks)
        sorted_indices = cupy.argsort(-d_ranks)
        d_sorted_src_solutions = d_src_solutions[sorted_indices]

        # 1. Elite: Keep the best
        d_dst_solutions[:elite_size] = d_sorted_src_solutions[:elite_size]

        # 2. Crossover: Blend Crossover (BLX-alpha)
        #    Select parents from the top percentile
        parent_pool_size = int(data_size * options.selection_percentile)

        #    Randomly pair parents
        p1_indices = rng.randint(0, parent_pool_size, crossover_size)
        p2_indices = rng.randint(0, parent_pool_size, crossover_size)

        p1 = d_sorted_src_solutions[p1_indices]
        p2 = d_sorted_src_solutions[p2_indices]

        # Calculate difference vectors
        diff_real = p2.real - p1.real
        diff_imag = p2.imag - p1.imag

        alpha = options.blend_alpha

        # Generate independant weights for Real and Imaginary parts
        # This creates a 2D search area instead of a 1D
        u_real = rng.uniform(-alpha, 1.0 + alpha, crossover_size)
        u_imag = rng.uniform(-alpha, 1.0 + alpha, crossover_size)

        child_real = p1.real + (u_real * diff_real)
        child_imag = p1.imag + (u_imag * diff_imag)

        # Apply Crossover
        d_dst_solutions[idx_elite_end:idx_cross_end] = child_real + 1j * child_imag

        # 3. Mutation: Perturb existing solutions
        #    Pick random candidates from the full population
        mut_indices = rng.randint(0, data_size, mutation_size)
        mut_candidates = d_sorted_src_solutions[mut_indices]

        #    Generate Independent Scaling Factors for Real and Imaginary parts
        #    Range: [1 - strength, 1 + strength]
        noise_real = rng.normal(0, options.mutation_strength, mutation_size)
        noise_imag = rng.normal(0, options.mutation_strength, mutation_size)

        #    Apply Mutation: Scale Real/Imag independently to allow "rotation" off the line
        d_dst_solutions[idx_cross_end:idx_mut_end] = (
            mut_candidates.real * (1.0 + noise_real)
        ) + 1j * (mut_candidates.imag * (1.0 + noise_imag))

        # 4. Random Injection: Fresh genetic material
        rand_real = rng.uniform(min_r, max_r, random_size, dtype=cupy.float64)
        rand_imag = rng.uniform(min_r, max_r, random_size, dtype=cupy.float64)
        d_dst_solutions[idx_mut_end:] = rand_real + 1j * rand_imag

        d_src_solutions, d_dst_solutions = d_dst_solutions, d_src_solutions

    d_real_cont = cupy.ascontiguousarray(d_src_solutions.real)
    d_imag_cont = cupy.ascontiguousarray(d_src_solutions.imag)

    # Final Rank
    fitness_gpu(
        (blocks_per_grid,),
        (threads_per_block,),
        (
            d_coeffs_real,
            d_coeffs_imag,
            d_coeffs_real.size,
            d_real_cont,
            d_imag_cont,
            d_ranks,
            data_size,
            d_y_real,
            d_y_imag,
        ),
        **kwargs,
    )

    # Filtering & Return
    quality_threshold = 10 ** (options.root_precision + 1)
    d_high_quality_solutions = d_src_solutions[d_ranks > quality_threshold]

    if d_high_quality_solutions.size == 0:
        return np.array([])

    rounded_real = cupy.round(d_high_quality_solutions.real, options.root_precision)
    rounded_imag = cupy.round(d_high_quality_solutions.imag, options.root_precision)

    d_unique = cupy.unique(rounded_real + 1j * rounded_imag)

    # Sort the unique roots and copy back to CPU
    final_solutions_gpu = cupy.sort(d_unique)
    return final_solutions_gpu.get()
