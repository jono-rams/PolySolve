# Attempt to import CuPy for CUDA acceleration.
# If CuPy is not installed, the CUDA functionality will not be available.
try:
    import cupy

    _CUPY_AVAILABLE: bool = True
except ImportError:
    cupy = None  # type: ignore[assignment]
    _CUPY_AVAILABLE = False

# The CUDA kernels for the fitness function
_FITNESS_KERNEL_FLOAT = """
extern "C" __global__ void fitness_kernel(
    const double* __restrict__ coefficients, 
    int num_coefficients, 
    const double* __restrict__ x_vals, 
    double* __restrict__ ranks, 
    int size, 
    double y_val)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size)
    {
        double ans = coefficients[0];
        double x = x_vals[idx];

        for (int i = 1; i < num_coefficients; ++i)
        {
            ans = ans * x + coefficients[i];
        }

        ans -= y_val;
        
        if (isinf(ans) || isnan(ans)) {
            ranks[idx] = 0.0;
        } else {
            ranks[idx] = 1.0 / (fabs(ans) + 1e-15);
        }
    }
}
"""

_FITNESS_KERNEL_FLOAT_DYNAMIC = """
extern "C" __global__ void fitness_kernel_shared(
    const double* __restrict__ coefficients, 
    int num_coefficients, 
    const double* __restrict__ x_vals, 
    double* __restrict__ ranks, 
    int size, 
    double y_val)
{
    // Dynamic Shared Memory declaration
    extern __shared__ double s_coeffs[];

    for (int i = threadIdx.x; i < num_coefficients; i += blockDim.x) {
        s_coeffs[i] = coefficients[i];
    }

    __syncthreads();

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size)
    {
        double ans = s_coeffs[0];
        double x = x_vals[idx];

        for (int i = 1; i < num_coefficients; ++i)
        {
            ans = ans * x + s_coeffs[i];
        }

        ans -= y_val;
        
        if (isinf(ans) || isnan(ans)) {
            ranks[idx] = 0.0;
        } else {
            ranks[idx] = 1.0 / (fabs(ans) + 1e-15);
        }
    }
}
"""

_FITNESS_KERNEL_COMPLEX = """
struct Complex {
    double r;
    double i;
};

__device__ Complex c_add(Complex a, Complex b) {
    return {a.r + b.r, a.i + b.i};
}

__device__ Complex c_mul(Complex a, Complex b) {
    return {
        a.r * b.r - a.i * b.i, 
        a.r * b.i + a.i * b.r 
    };
}

__device__ double c_abs(Complex a) {
    return sqrt(a.r * a.r + a.i * a.i);
}

extern "C" __global__ void fitness_kernel_complex(
    const double* __restrict__ coeffs_real, 
    const double* __restrict__ coeffs_imag,
    int num_coefficients, 
    const double* __restrict__ sol_real,
    const double* __restrict__ sol_imag,
    double* __restrict__ ranks, 
    int size,
    double y_real,
    double y_imag)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size)
    {
        Complex x = {sol_real[idx], sol_imag[idx]};
        Complex ans = {coeffs_real[0], coeffs_imag[0]};

        for (int i = 1; i < num_coefficients; ++i)
        {
            Complex c = {coeffs_real[i], coeffs_imag[i]};
            ans = c_mul(ans, x);
            ans = c_add(ans, c);
        }

        Complex diff = {ans.r - y_real, ans.i - y_imag};
        
        if (isinf(diff.r) || isinf(diff.i) || isnan(diff.r) || isnan(diff.i)) {
            ranks[idx] = 0.0;
        } else {
            double modulus = hypot(diff.r, diff.i); 
            ranks[idx] = 1.0 / (modulus + 1e-15);
        }
    }
}
"""

_FITNESS_KERNEL_COMPLEX_DYNAMIC = """
struct Complex {
    double r;
    double i;
};

__device__ Complex c_add(Complex a, Complex b) {
    return {a.r + b.r, a.i + b.i};
}

__device__ Complex c_mul(Complex a, Complex b) {
    return {
        a.r * b.r - a.i * b.i, 
        a.r * b.i + a.i * b.r 
    };
}

__device__ double c_abs(Complex a) {
    return sqrt(a.r * a.r + a.i * a.i);
}

extern "C" __global__ void fitness_kernel_complex_shared(
    const double* __restrict__ coeffs_real, 
    const double* __restrict__ coeffs_imag,
    int num_coefficients, 
    const double* __restrict__ sol_real,
    const double* __restrict__ sol_imag,
    double* __restrict__ ranks, 
    int size,
    double y_real,
    double y_imag)
{
    // Dynamic Shared Memory declaration
    extern __shared__ double s_memory[];

    for (int i = threadIdx.x; i < num_coefficients; i += blockDim.x) {
        s_memory[2 * i]     = coeffs_real[i];
        s_memory[2 * i + 1] = coeffs_imag[i];
    }

    __syncthreads();

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size)
    {
        Complex x = {sol_real[idx], sol_imag[idx]};
        Complex ans = {s_memory[0], s_memory[1]};

        for (int i = 1; i < num_coefficients; ++i)
        {
            Complex c = {s_memory[2 * i], s_memory[2 * i + 1]};
            ans = c_mul(ans, x);
            ans = c_add(ans, c);
        }

        Complex diff = {ans.r - y_real, ans.i - y_imag};

        if (isinf(diff.r) || isinf(diff.i) || isnan(diff.r) || isnan(diff.i)) {
            ranks[idx] = 0.0;
        } else {
            double modulus = hypot(diff.r, diff.i); 
            ranks[idx] = 1.0 / (modulus + 1e-15);
        }
    }
}
"""
