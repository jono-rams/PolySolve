import warnings
from typing import Any, Union

import numpy as np

from .kernels_cpu import (
    _calculate_ranks_complex_deflated_numba,
    _calculate_ranks_complex_numba,
    _calculate_ranks_deflated_numba,
    _calculate_ranks_numba,
    _calculate_ranks_real_x_complex_coeffs_deflated_numba,
    _calculate_ranks_real_x_complex_coeffs_numba,
)
from .kernels_cuda import _get_cuda_kernel, cupy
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


def _normalize_polynomial(
    coefficients: np.ndarray, y_val: Union[float, complex]
) -> tuple[np.ndarray, Union[float, complex]]:
    """
    Normalizes polynomial coefficients and target y_val by max(|coefficients|).

    Guards against zero or non-finite scales so fitness ranks, polishing, and
    residual thresholds remain scale-invariant.
    """
    coeffs = np.asarray(coefficients)
    if coeffs.size == 0:
        return coeffs, y_val

    scale = float(np.max(np.abs(coeffs)))
    if scale == 0.0 or not np.isfinite(scale):
        return coeffs, y_val

    return coeffs / scale, y_val / scale


def _select_top_k_indices(ranks: np.ndarray, k: int) -> np.ndarray:
    """
    Returns indices of the k largest entries in ranks without out-of-bounds
    argpartition errors when k <= 0 or k >= ranks.size.
    """
    if k <= 0 or ranks.size == 0:
        return np.empty(0, dtype=np.intp)
    if k >= ranks.size:
        return np.arange(ranks.size, dtype=np.intp)
    return np.argpartition(-ranks, k - 1)[:k]


def _eval_poly_and_deriv(
    coeffs: np.ndarray, y_val: Union[float, complex], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Horner evaluation returning (P(x) - y_val, P'(x)).
    """
    dtype = np.result_type(coeffs.dtype, np.asarray(y_val).dtype, x.dtype)
    n = len(coeffs)
    if n == 0:
        zeros = np.zeros(x.shape, dtype=dtype)
        return zeros - y_val, zeros

    q = np.full(x.shape, coeffs[0], dtype=dtype)
    dq = np.zeros(x.shape, dtype=dtype)
    for i in range(1, n):
        dq = dq * x + q
        q = q * x + coeffs[i]

    q = q - y_val
    return q, dq


def _deduplicate_seeds(
    seeds: np.ndarray, is_complex: bool, decimals: int = 6
) -> np.ndarray:
    """Coarsely deduplicates finite candidate seeds before Newton polishing."""
    finite_seeds = seeds[np.isfinite(seeds)]
    if finite_seeds.size == 0:
        return finite_seeds

    if is_complex:
        r_real = np.round(finite_seeds.real, decimals)
        r_imag = np.round(finite_seeds.imag, decimals)
        r_real = np.where(r_real == 0.0, 0.0, r_real)
        r_imag = np.where(r_imag == 0.0, 0.0, r_imag)
        _, unique_idx = np.unique(r_real + 1j * r_imag, return_index=True)
    else:
        rounded = np.round(finite_seeds, decimals)
        rounded = np.where(rounded == 0.0, 0.0, rounded)
        _, unique_idx = np.unique(rounded, return_index=True)

    return finite_seeds[unique_idx]


def _eval_newton_step_safe(coeffs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Computes P(z) / P'(z) without overflow for arbitrary polynomial degree
    using the reciprocal polynomial Q(w) = w^n P(1/w) whenever |z| > 1.
    """
    n = len(coeffs) - 1
    z_arr = np.asarray(z, dtype=np.complex128)
    ratio = np.zeros_like(z_arr)
    if n <= 0 or z_arr.size == 0:
        return ratio

    abs_z = np.abs(z_arr)
    small = abs_z <= 1.0
    if np.any(small):
        zs = z_arr[small]
        p = np.full(zs.shape, coeffs[0], dtype=np.complex128)
        dp = np.zeros(zs.shape, dtype=np.complex128)
        for ck in coeffs[1:]:
            dp = dp * zs + p
            p = p * zs + ck
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            abs_dp = np.abs(dp)
            ratio[small] = np.where(
                np.isfinite(abs_dp) & (abs_dp > 1e-300), p / dp, 0.0
            )

    large = ~small
    if np.any(large):
        zl = z_arr[large]
        w = 1.0 / zl
        rev = coeffs[::-1]
        q = np.full(w.shape, rev[0], dtype=np.complex128)
        dq = np.zeros(w.shape, dtype=np.complex128)
        for ck in rev[1:]:
            dq = dq * w + q
            q = q * w + ck
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            abs_q = np.abs(q)
            denom = np.where(
                np.isfinite(abs_q) & (abs_q > 1e-300), n - w * (dq / q), np.inf
            )
            abs_denom = np.abs(denom)
            ratio[large] = np.where(
                np.isfinite(abs_denom) & (abs_denom > 1e-300), zl / denom, 0.0
            )

    return np.where(np.isfinite(ratio), ratio, 0.0)


def _relative_backward_error(coeffs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Computes Bini's overflow-safe relative backward error:
        |P(z)| / sum(|c_k| * |z|^(n-k))
    using the reciprocal polynomial whenever |z| > 1.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    c = np.asarray(coeffs, dtype=np.complex128)
    if z_arr.size == 0 or c.size == 0:
        return np.array([], dtype=np.float64)

    ca = np.abs(c)
    err = np.full(z_arr.shape, np.inf, dtype=np.float64)
    abs_z = np.abs(z_arr)
    small = abs_z <= 1.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if np.any(small):
            zs = z_arr[small]
            az = abs_z[small]
            p = np.full(zs.shape, c[0], dtype=np.complex128)
            b = np.full(zs.shape, ca[0], dtype=np.float64)
            for ck, cak in zip(c[1:], ca[1:]):
                p = p * zs + ck
                b = b * az + cak
            err[small] = np.abs(p) / np.maximum(b, 1e-300)

        large = ~small
        if np.any(large):
            zl = z_arr[large]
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

    return err


def _eval_deriv_mag_safe(coeffs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Computes a relative derivative magnitude |P'(z)| / sum(|c_k| |z|^(n-k))
    (using the reciprocal polynomial when |z| > 1) so tiny simple roots on
    wide-dynamic-range polynomials are not mistaken for multiple roots.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    c = np.asarray(coeffs, dtype=np.complex128)
    n = len(c) - 1
    if z_arr.size == 0 or n <= 0:
        return np.zeros(z_arr.shape, dtype=np.float64)

    ca = np.abs(c)
    mags = np.zeros(z_arr.shape, dtype=np.float64)
    abs_z = np.abs(z_arr)
    small = abs_z <= 1.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if np.any(small):
            zs = z_arr[small]
            az = abs_z[small]
            p = np.full(zs.shape, c[0], dtype=np.complex128)
            dp = np.zeros(zs.shape, dtype=np.complex128)
            b = np.full(zs.shape, ca[0], dtype=np.float64)
            for ck, cak in zip(c[1:], ca[1:]):
                dp = dp * zs + p
                p = p * zs + ck
                b = b * az + cak
            mags[small] = np.abs(dp) / np.maximum(b, 1e-300)

        large = ~small
        if np.any(large):
            zl = z_arr[large]
            w = 1.0 / zl
            aw = np.abs(w)
            rev = c[::-1]
            reva = ca[::-1]
            q = np.full(w.shape, rev[0], dtype=np.complex128)
            dq = np.zeros(w.shape, dtype=np.complex128)
            b = np.full(w.shape, reva[0], dtype=np.float64)
            for ck, cak in zip(rev[1:], reva[1:]):
                dq = dq * w + q
                q = q * w + ck
                b = b * aw + cak
            mags[large] = np.abs(n * q - w * dq) / np.maximum(b, 1e-300)

    return np.where(np.isfinite(mags), mags, np.inf)


def _polish_roots_aberth_ehrlich(
    ga_seeds: np.ndarray,
    coeffs: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-14,
) -> np.ndarray:
    """
    Refines complex polynomial roots simultaneously using overflow-safe
    Aberth-Ehrlich iteration seeded with top GA candidates and completed on
    a Bini-scaled asymmetric circle.
    """
    c = np.asarray(coeffs, dtype=np.complex128).copy()

    # Strip exact leading zeros
    while c.size > 1 and c[0] == 0.0:
        c = c[1:]

    # Deflate exact trailing zeros (roots at 0.0 + 0.0j)
    zero_mult = 0
    while c.size > 1 and c[-1] == 0.0:
        c = c[:-1]
        zero_mult += 1

    zero_roots = np.zeros(zero_mult, dtype=np.complex128)
    n = c.size - 1
    if n <= 0:
        return zero_roots

    scale = float(np.max(np.abs(c)))
    if scale > 0.0 and np.isfinite(scale):
        c = c / scale

    if n == 1:
        linear_root = np.array([-c[1] / c[0]], dtype=np.complex128)
        return (
            np.concatenate((zero_roots, linear_root))
            if zero_mult > 0
            else linear_root
        )

    # Build n distinct initial seeds: prioritize already-accurate GA candidates
    # (berr < 1e-3) so coarse giant-Cauchy-bound seeds never destabilize inner roots.
    init_list: list[complex] = []
    if ga_seeds.size > 0:
        finite_ga = ga_seeds.astype(np.complex128, copy=False)
        finite_ga = finite_ga[np.isfinite(finite_ga) & (np.abs(finite_ga) > 0.0)]
        if finite_ga.size > 0:
            dedup = _deduplicate_seeds(finite_ga, is_complex=True, decimals=4)
            berr = _relative_backward_error(c, dedup)
            good_mask = np.isfinite(berr) & (berr < 1e-3)
            dedup = dedup[good_mask]
            berr = berr[good_mask]
            order = np.argsort(berr, kind="mergesort")
            for idx in order:
                cand = complex(dedup[idx])
                if all(abs(cand - s) >= 1e-3 for s in init_list):
                    init_list.append(cand)
                    if len(init_list) == n:
                        break

    # Complete remaining seeds on a Bini-scaled asymmetric circle
    if len(init_list) < n:
        c0_abs = abs(c[0])
        cn_abs = abs(c[-1])
        if c0_abs > 0.0 and cn_abs > 0.0:
            r0 = float((cn_abs / max(c0_abs, 1e-300)) ** (1.0 / n))
            if not np.isfinite(r0) or r0 == 0.0:
                r0 = 1.0
            else:
                r0 = float(np.clip(r0, 0.1, 10.0))
        else:
            r0 = 1.0

        angles = 2.0 * np.pi * (np.arange(n) + 0.13) / n
        circle = r0 * np.exp(1j * angles)

        if not init_list:
            init_list = [complex(val) for val in circle]
        else:
            existing = np.array(init_list, dtype=np.complex128)
            dists = np.min(np.abs(circle[:, None] - existing[None, :]), axis=1)
            for idx in np.argsort(-dists):
                init_list.append(complex(circle[idx]))
                if len(init_list) == n:
                    break

    z = np.array(init_list[:n], dtype=np.complex128)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_iter):
            newton_step = _eval_newton_step_safe(c, z)
            diff = z[:, None] - z[None, :]
            np.fill_diagonal(diff, np.inf)
            diff = np.where(np.abs(diff) < 1e-300, 1e-12, diff)
            s = np.sum(1.0 / diff, axis=1)
            denom = 1.0 - newton_step * s
            abs_denom = np.abs(denom)
            step = np.where(
                np.isfinite(abs_denom) & (abs_denom > 1e-300),
                newton_step / denom,
                newton_step,
            )
            step = np.where(np.isfinite(step), step, 0.0)
            z = z - step
            rel_step = np.abs(step) / np.maximum(1.0, np.abs(z))
            if np.max(rel_step) < tol:
                break

    if zero_mult > 0:
        return np.concatenate((zero_roots, z))
    return z


def _polish_roots_newton(
    seeds: np.ndarray,
    norm_coeffs: np.ndarray,
    norm_y: Union[float, complex],
    is_complex: bool,
    bound: float,
) -> np.ndarray:
    """
    Refines candidate roots using vectorized Newton-Raphson (or Gauss-Newton
    on the real line when coefficients are complex and is_complex=False).
    """
    del bound
    is_complex_coeffs = bool(np.iscomplexobj(norm_coeffs))

    if is_complex:
        x = seeds.astype(np.complex128, copy=True)
        coeffs_eval = norm_coeffs.astype(np.complex128, copy=False)
        y_eval: Union[float, complex] = complex(norm_y)
    elif is_complex_coeffs:
        x = seeds.astype(np.float64, copy=True)
        coeffs_eval = norm_coeffs.astype(np.complex128, copy=False)
        y_eval = complex(norm_y)
    else:
        x = seeds.astype(np.float64, copy=True)
        coeffs_eval = norm_coeffs.astype(np.float64, copy=False)
        y_eval = float(norm_y.real)

    x = _deduplicate_seeds(x, is_complex)
    if x.size == 0:
        return x

    x = x.copy()
    max_iter = 60
    max_backtrack = 6

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q, dq = _eval_poly_and_deriv(coeffs_eval, y_eval, x)
        abs_q = np.abs(q)
        active = np.isfinite(x) & np.isfinite(abs_q) & (abs_q > 0.0)

        for _ in range(max_iter):
            if not np.any(active):
                break

            idx = np.flatnonzero(active)
            xi = x[idx]
            qi = q[idx]
            dqi = dq[idx]
            abs_qi = abs_q[idx]
            abs_dqi = np.abs(dqi)

            # Stop updating singular candidates without discarding them;
            # their residual may already be tiny near a repeated root.
            valid_deriv = np.isfinite(abs_dqi) & (abs_dqi > 1e-15)
            if np.any(~valid_deriv):
                active[idx[~valid_deriv]] = False

            idx = idx[valid_deriv]
            if idx.size == 0:
                break

            xi = xi[valid_deriv]
            qi = qi[valid_deriv]
            dqi = dqi[valid_deriv]
            abs_qi = abs_qi[valid_deriv]
            abs_dqi = abs_dqi[valid_deriv]

            if not is_complex and is_complex_coeffs:
                # Gauss-Newton step constrained strictly to the real line
                step = (np.conj(dqi) * qi).real / (abs_dqi * abs_dqi)
            else:
                step = qi / dqi

            valid_step = np.isfinite(step) & (np.abs(step) > 0.0)
            if np.any(~valid_step):
                active[idx[~valid_step]] = False

            idx = idx[valid_step]
            if idx.size == 0:
                break

            xi = xi[valid_step]
            qi = qi[valid_step]
            abs_qi = abs_qi[valid_step]
            step = step[valid_step]

            accepted = np.zeros(idx.size, dtype=bool)
            best_x = xi.copy()
            best_q = qi.copy()
            best_dq = dq[idx].copy()
            best_abs_q = abs_qi.copy()

            step_scale = 1.0
            remaining = np.arange(idx.size)
            for _ in range(max_backtrack):
                if remaining.size == 0:
                    break
                cand_x = xi[remaining] - step_scale * step[remaining]
                cand_q, cand_dq = _eval_poly_and_deriv(
                    coeffs_eval, y_eval, cand_x
                )
                cand_abs_q = np.abs(cand_q)
                improved = (
                    np.isfinite(cand_x)
                    & np.isfinite(cand_abs_q)
                    & (cand_abs_q <= best_abs_q[remaining])
                )
                if np.any(improved):
                    imp_pos = remaining[improved]
                    best_x[imp_pos] = cand_x[improved]
                    best_q[imp_pos] = cand_q[improved]
                    best_dq[imp_pos] = cand_dq[improved]
                    best_abs_q[imp_pos] = cand_abs_q[improved]
                    accepted[imp_pos] = True
                remaining = remaining[~improved]
                step_scale *= 0.5

            x[idx] = best_x
            q[idx] = best_q
            dq[idx] = best_dq
            abs_q[idx] = best_abs_q

            stalled = (~accepted) | (best_abs_q == 0.0) | (best_x == xi)
            if np.any(stalled):
                active[idx[stalled]] = False

    return x


def _cluster_roots(
    candidates: np.ndarray,
    residuals: np.ndarray,
    derivs: np.ndarray,
    root_precision: int,
    is_complex: bool,
    polished: bool,
) -> np.ndarray:
    """
    Clusters accepted candidate roots by ascending residual using Euclidean
    tolerance clustering, snapping -0.0 and tiny imaginary parts cleanly.
    """
    out_dtype = np.complex128 if is_complex else np.float64
    if candidates.size == 0:
        return np.array([], dtype=out_dtype)

    order = np.argsort(residuals, kind="mergesort")
    cluster_tol = 10.0 ** (-root_precision)

    kept_roots: list[Any] = []
    kept_tols: list[float] = []

    for idx in order:
        cand = candidates[idx]
        deriv_mag = float(derivs[idx])
        if not polished and deriv_mag < 1e-4:
            cand_tol = max(cluster_tol, 1e-3)
        elif polished and deriv_mag < 1e-6:
            # Multiple roots in float64 cannot resolve tighter than eps^(1/m)
            # (e.g. ~2e-5 for a triple root), even after Newton polish.
            cand_tol = max(cluster_tol, 1e-4)
        else:
            cand_tol = cluster_tol

        is_duplicate = False
        for rep, rep_tol in zip(kept_roots, kept_tols):
            if abs(cand - rep) <= max(cand_tol, rep_tol):
                is_duplicate = True
                break

        if not is_duplicate:
            kept_roots.append(cand)
            kept_tols.append(cand_tol)

    result = np.array(kept_roots, dtype=out_dtype)

    if is_complex:
        real_part = np.where(result.real == 0.0, 0.0, result.real)
        imag_part = np.where(np.abs(result.imag) < 1e-14, 0.0, result.imag)
        result = (real_part + 1j * imag_part).astype(np.complex128)
    else:
        result = np.where(result == 0.0, 0.0, result).astype(np.float64)

    return np.sort(result)


def _snap_real_roots_newton(
    real_cands: np.ndarray,
    norm_coeffs: np.ndarray,
    norm_y: Union[float, complex],
    shifted_coeffs: np.ndarray,
    max_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies a 1-to-1 damped real-line Newton (or Gauss-Newton for complex
    coefficients) snap without duplicating candidates. Accepts an update only
    when finite and strictly improving Bini relative backward error.
    """
    best_x = real_cands.astype(np.float64, copy=True)
    if best_x.size == 0:
        return best_x, np.array([], dtype=np.float64)

    best_berr = _relative_backward_error(shifted_coeffs, best_x)
    is_complex_coeffs = bool(np.iscomplexobj(norm_coeffs))
    if is_complex_coeffs:
        coeffs_eval = norm_coeffs.astype(np.complex128, copy=False)
        y_eval: Union[float, complex] = complex(norm_y)
    else:
        coeffs_eval = norm_coeffs.astype(np.float64, copy=False)
        y_eval = float(norm_y.real)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_iter):
            q, dq = _eval_poly_and_deriv(coeffs_eval, y_eval, best_x)
            abs_dq = np.abs(dq)
            valid = (
                np.isfinite(best_x)
                & np.isfinite(q)
                & np.isfinite(abs_dq)
                & (abs_dq > 1e-300)
            )
            if not np.any(valid):
                break

            idx = np.flatnonzero(valid)
            qi = q[idx]
            dqi = dq[idx]
            if is_complex_coeffs:
                abs_dqi = np.abs(dqi)
                step = (np.conj(dqi) * qi).real / (abs_dqi * abs_dqi)
            else:
                step = qi / dqi

            valid_step = np.isfinite(step) & (np.abs(step) > 0.0)
            if not np.any(valid_step):
                break

            idx = idx[valid_step]
            step = step[valid_step]
            improved_any = False

            for scale in (1.0, 0.5):
                cand_x = best_x[idx] - scale * step
                cand_berr = _relative_backward_error(shifted_coeffs, cand_x)
                better = (
                    np.isfinite(cand_x)
                    & np.isfinite(cand_berr)
                    & (cand_berr < best_berr[idx])
                )
                if np.any(better):
                    imp_idx = idx[better]
                    best_x[imp_idx] = cand_x[better]
                    best_berr[imp_idx] = cand_berr[better]
                    improved_any = True
                    # Do not re-test damped step for entries that already improved
                    still = ~better
                    if not np.any(still):
                        break
                    idx = idx[still]
                    step = step[still]

            if not improved_any:
                break

    return best_x, best_berr


def _finalize_roots(
    candidates: np.ndarray,
    ranks: np.ndarray,
    norm_coeffs: np.ndarray,
    norm_y: Union[float, complex],
    options: GA_Options,
    is_complex: bool,
    bound: float,
) -> np.ndarray:
    """
    Shared post-processing stage: optionally polishes candidates with Newton,
    verifies exact normalized residuals, and clusters accepted roots.
    """
    out_dtype = np.complex128 if is_complex else np.float64
    if candidates.size == 0:
        return np.array([], dtype=out_dtype)

    quality_threshold = 10.0 ** (options.root_precision + 1)
    tol_res = 10.0 ** (-(options.root_precision + 1))
    polish = bool(getattr(options, "polish", True))

    is_complex_coeffs = bool(np.iscomplexobj(norm_coeffs))
    if is_complex or is_complex_coeffs:
        coeffs_eval = norm_coeffs.astype(np.complex128, copy=False)
        y_eval: Union[float, complex] = complex(norm_y)
    else:
        coeffs_eval = norm_coeffs.astype(np.float64, copy=False)
        y_eval = float(norm_y.real)

    if polish:
        hq_idx = np.flatnonzero(ranks > quality_threshold)
        top_k = min(
            candidates.size, max(512, 64 * max(1, len(norm_coeffs) - 1))
        )
        top_idx = _select_top_k_indices(ranks, top_k)
        selected_idx = np.union1d(hq_idx, top_idx)
        seeds = candidates[selected_idx]

        if is_complex:
            shifted_coeffs = norm_coeffs.astype(np.complex128, copy=True)
            shifted_coeffs[-1] = shifted_coeffs[-1] - complex(norm_y)
            eval_cands = _polish_roots_aberth_ehrlich(seeds, shifted_coeffs)
            if eval_cands.size == 0:
                return np.array([], dtype=out_dtype)

            berr = _relative_backward_error(shifted_coeffs, eval_cands)
            berr_tol = max(10.0 ** (-(options.root_precision + 1)), 1e-11)
            mask = np.isfinite(eval_cands) & np.isfinite(berr) & (berr < berr_tol)
            if not np.any(mask):
                return np.array([], dtype=out_dtype)

            deriv_mags = _eval_deriv_mag_safe(shifted_coeffs, eval_cands[mask])
            return _cluster_roots(
                eval_cands[mask],
                berr[mask],
                deriv_mags,
                options.root_precision,
                is_complex=True,
                polished=True,
            )

        # Real-line polish (is_complex=False, polish=True):
        # Run simultaneous Aberth-Ehrlich, keep candidates near the real axis,
        # snap them on the real line without worsening backward error, and
        # verify via overflow-safe Bini relative backward error.
        shifted_coeffs = norm_coeffs.astype(np.complex128, copy=True)
        shifted_coeffs[-1] = shifted_coeffs[-1] - complex(norm_y)
        ae_roots = _polish_roots_aberth_ehrlich(seeds, shifted_coeffs)
        if ae_roots.size == 0:
            return np.array([], dtype=np.float64)

        imag_tol = max(1e-3, 10.0 ** (-options.root_precision)) * np.maximum(
            1.0, np.abs(ae_roots.real)
        )
        near_real = ae_roots[
            np.isfinite(ae_roots) & (np.abs(ae_roots.imag) <= imag_tol)
        ]
        if near_real.size == 0:
            return np.array([], dtype=np.float64)

        real_cands = near_real.real.astype(np.float64, copy=False)
        best_real, best_berr = _snap_real_roots_newton(
            real_cands, norm_coeffs, norm_y, shifted_coeffs
        )

        berr_tol = max(10.0 ** (-(options.root_precision + 1)), 1e-11)
        mask = (
            np.isfinite(best_real)
            & np.isfinite(best_berr)
            & (best_berr < berr_tol)
        )
        if not np.any(mask):
            return np.array([], dtype=np.float64)

        deriv_mags = _eval_deriv_mag_safe(shifted_coeffs, best_real[mask])
        return _cluster_roots(
            best_real[mask],
            best_berr[mask],
            deriv_mags,
            options.root_precision,
            is_complex=False,
            polished=True,
        )
    else:
        eval_cands = candidates[ranks > quality_threshold]

    if eval_cands.size == 0:
        return np.array([], dtype=out_dtype)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q, dq = _eval_poly_and_deriv(coeffs_eval, y_eval, eval_cands)
        res = np.abs(q)
        deriv_mags = np.abs(dq)

    mask = np.isfinite(eval_cands) & np.isfinite(res) & (res < tol_res)
    if not np.any(mask):
        return np.array([], dtype=out_dtype)

    return _cluster_roots(
        eval_cands[mask],
        res[mask],
        deriv_mags[mask],
        options.root_precision,
        is_complex,
        polished=polish,
    )


def _select_cuda_final_indices(
    d_ranks: Any,
    data_size: int,
    num_coeffs: int,
    options: GA_Options,
) -> Any:
    """
    Selects GPU indices for final root polishing/filtering so only a compact
    subset is transferred back to the host.
    """
    quality_threshold = 10.0 ** (options.root_precision + 1)
    polish = bool(getattr(options, "polish", True))
    hq_indices = cupy.flatnonzero(d_ranks > quality_threshold)

    if not polish:
        return hq_indices

    top_k = min(data_size, max(512, 64 * max(1, num_coeffs - 1)))
    if top_k >= data_size:
        top_indices = cupy.arange(data_size, dtype=cupy.intp)
    else:
        top_indices = cupy.argpartition(-d_ranks, top_k - 1)[:top_k]

    if hq_indices.size > 0:
        return cupy.unique(cupy.concatenate((hq_indices, top_indices)))
    return top_indices


def _finalize_deflated_roots(
    accumulated_roots: list[Any],
    norm_coeffs: np.ndarray,
    norm_y: Union[float, complex],
    root_precision: int,
    is_complex: bool,
) -> np.ndarray:
    """
    Runs a final clustering pass over roots collected across implicit Maehly
    deflation rounds using exact residuals and derivatives of the original
    polynomial.
    """
    out_dtype = np.complex128 if is_complex else np.float64
    if not accumulated_roots:
        return np.array([], dtype=out_dtype)

    roots_arr = np.array(accumulated_roots, dtype=out_dtype)
    shifted_coeffs = norm_coeffs.astype(np.complex128, copy=True)
    shifted_coeffs[-1] = shifted_coeffs[-1] - complex(norm_y)
    berr = _relative_backward_error(shifted_coeffs, roots_arr)
    deriv_mags = _eval_deriv_mag_safe(shifted_coeffs, roots_arr)
    return _cluster_roots(
        roots_arr,
        berr,
        deriv_mags,
        root_precision,
        is_complex=is_complex,
        polished=False,
    )


def solve_x_numpy(
    coefficients: np.ndarray, y_val: float, options: GA_Options
) -> np.ndarray:
    """Real-valued genetic algorithm solver using NumPy and Numba (CPU)."""
    data_size = options.data_size
    if data_size <= 0:
        return np.array([], dtype=np.float64)

    norm_coeffs, norm_y = _normalize_polynomial(coefficients, y_val)
    is_complex_coeffs = bool(np.iscomplexobj(norm_coeffs))

    if is_complex_coeffs:
        eval_coeffs = norm_coeffs.astype(np.complex128, copy=False)
        eval_y: Union[float, complex] = complex(norm_y)
    else:
        eval_coeffs = norm_coeffs.astype(np.float64, copy=False)
        eval_y = float(norm_y.real)

    elite_size = int(data_size * options.elite_ratio)
    crossover_size = int(data_size * options.crossover_ratio)
    mutation_size = int(data_size * options.mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound
    additive_std = options.mutation_strength * 1e-2 * max(1.0, bound)

    polish = bool(getattr(options, "polish", True))
    use_deflation = bool(getattr(options, "deflate", False)) and not polish
    degree = max(1, len(coefficients) - 1)
    max_rounds = degree if use_deflation else 1
    pole_eps = float(max(1e-7, 0.5 * (10.0 ** (-options.root_precision))))
    cluster_tol = 10.0 ** (-options.root_precision)

    rng = np.random.default_rng(options.seed)
    dst_solutions = np.empty(data_size, dtype=np.float64)
    ranks = np.empty(data_size, dtype=np.float64)
    accumulated_roots: list[float] = []

    def _eval_ranks(
        solutions: np.ndarray, found_arr: Union[np.ndarray, None]
    ) -> None:
        if found_arr is not None and found_arr.size > 0:
            if is_complex_coeffs:
                _calculate_ranks_real_x_complex_coeffs_deflated_numba(
                    solutions, eval_coeffs, eval_y, found_arr, pole_eps, ranks
                )
            else:
                _calculate_ranks_deflated_numba(
                    solutions, eval_coeffs, eval_y, found_arr, pole_eps, ranks
                )
        elif is_complex_coeffs:
            _calculate_ranks_real_x_complex_coeffs_numba(
                solutions, eval_coeffs, eval_y, ranks
            )
        else:
            _calculate_ranks_numba(solutions, eval_coeffs, eval_y, ranks)

    for _ in range(max_rounds):
        src_solutions = rng.uniform(min_r, max_r, data_size)
        found_arr = (
            np.array(accumulated_roots, dtype=np.float64)
            if accumulated_roots
            else None
        )

        for _ in range(options.num_of_generations):
            _eval_ranks(src_solutions, found_arr)

            # 1. Elitism: Keep the best solutions as-is
            if elite_size > 0:
                elite_indices = _select_top_k_indices(ranks, elite_size)
                dst_solutions[:idx_elite_end] = src_solutions[elite_indices]

            # 2. Crossover: Breed two parents from the fitter parent pool
            if crossover_size > 0:
                parent_pool_size = max(
                    1,
                    min(data_size, int(data_size * options.selection_percentile)),
                )
                parent_pool_indices = _select_top_k_indices(
                    ranks, parent_pool_size
                )

                parents1 = src_solutions[
                    rng.choice(parent_pool_indices, crossover_size)
                ]
                parents2 = src_solutions[
                    rng.choice(parent_pool_indices, crossover_size)
                ]

                alpha = options.blend_alpha
                p_min = np.minimum(parents1, parents2)
                p_max = np.maximum(parents1, parents2)
                parent_range = p_max - p_min
                new_min = p_min - (alpha * parent_range)
                new_max = p_max + (alpha * parent_range)

                dst_solutions[idx_elite_end:idx_cross_end] = rng.uniform(
                    new_min, new_max
                )

            # 3. Mutation: Multiplicative + small additive perturbation (escapes x=0)
            if mutation_size > 0:
                mutation_candidates = src_solutions[
                    rng.integers(0, data_size, mutation_size)
                ]
                noise = rng.normal(0.0, options.mutation_strength, mutation_size)
                additive_noise = rng.normal(0.0, additive_std, mutation_size)
                dst_solutions[idx_cross_end:idx_mut_end] = (
                    mutation_candidates * (1.0 + noise) + additive_noise
                )

            # 4. New Randoms: Add new blood to prevent getting stuck
            if random_size > 0:
                dst_solutions[idx_mut_end:] = rng.uniform(
                    min_r, max_r, random_size
                )

            src_solutions, dst_solutions = dst_solutions, src_solutions

        # Verify candidates against the untouched original polynomial
        _eval_ranks(src_solutions, None)
        round_roots = _finalize_roots(
            src_solutions,
            ranks,
            norm_coeffs,
            norm_y,
            options,
            is_complex=False,
            bound=bound,
        )

        if not use_deflation:
            return round_roots

        new_roots = [
            float(r)
            for r in round_roots
            if all(abs(float(r) - prev) > cluster_tol for prev in accumulated_roots)
        ]
        if not new_roots:
            break
        accumulated_roots.extend(new_roots)
        if len(accumulated_roots) >= degree:
            break

    return _finalize_deflated_roots(
        accumulated_roots,
        norm_coeffs,
        norm_y,
        options.root_precision,
        is_complex=False,
    )


def solve_complex_numpy(
    coefficients: np.ndarray, y_val: complex, options: GA_Options
) -> np.ndarray:
    """Complex-plane genetic algorithm solver using NumPy and Numba (CPU)."""
    data_size = options.data_size
    if data_size <= 0:
        return np.array([], dtype=np.complex128)

    norm_coeffs, norm_y = _normalize_polynomial(coefficients, y_val)
    coeffs_complex = norm_coeffs.astype(np.complex128, copy=False)
    eval_y = complex(norm_y)

    elite_size = int(data_size * options.elite_ratio)
    crossover_size = int(data_size * options.crossover_ratio)
    mutation_size = int(data_size * options.mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound
    additive_std = options.mutation_strength * 1e-2 * max(1.0, bound)

    polish = bool(getattr(options, "polish", True))
    use_deflation = bool(getattr(options, "deflate", False)) and not polish
    degree = max(1, len(coefficients) - 1)
    max_rounds = degree if use_deflation else 1
    pole_eps = float(max(1e-7, 0.5 * (10.0 ** (-options.root_precision))))
    cluster_tol = 10.0 ** (-options.root_precision)

    rng = np.random.default_rng(options.seed)
    dst_solutions = np.empty(data_size, dtype=np.complex128)
    ranks = np.empty(data_size, dtype=np.float64)
    accumulated_roots: list[complex] = []

    for _ in range(max_rounds):
        real_part = rng.uniform(min_r, max_r, data_size)
        imag_part = rng.uniform(min_r, max_r, data_size)
        src_solutions = real_part + 1j * imag_part
        found_arr = (
            np.array(accumulated_roots, dtype=np.complex128)
            if accumulated_roots
            else None
        )

        for _ in range(options.num_of_generations):
            if found_arr is not None and found_arr.size > 0:
                _calculate_ranks_complex_deflated_numba(
                    src_solutions,
                    coeffs_complex,
                    eval_y,
                    found_arr,
                    pole_eps,
                    ranks,
                )
            else:
                _calculate_ranks_complex_numba(
                    src_solutions, coeffs_complex, eval_y, ranks
                )

            # 1. Elitism
            if elite_size > 0:
                elite_indices = _select_top_k_indices(ranks, elite_size)
                dst_solutions[:idx_elite_end] = src_solutions[elite_indices]

            # 2. Crossover: 2D Blend Crossover (BLX-alpha)
            if crossover_size > 0:
                parent_pool_size = max(
                    1,
                    min(data_size, int(data_size * options.selection_percentile)),
                )
                parent_pool_indices = _select_top_k_indices(
                    ranks, parent_pool_size
                )

                p1 = src_solutions[
                    rng.choice(parent_pool_indices, crossover_size)
                ]
                p2 = src_solutions[
                    rng.choice(parent_pool_indices, crossover_size)
                ]

                diff_real = p2.real - p1.real
                diff_imag = p2.imag - p1.imag
                alpha = options.blend_alpha

                u_real = rng.uniform(-alpha, 1.0 + alpha, crossover_size)
                u_imag = rng.uniform(-alpha, 1.0 + alpha, crossover_size)

                child_real = p1.real + (u_real * diff_real)
                child_imag = p1.imag + (u_imag * diff_imag)
                dst_solutions[idx_elite_end:idx_cross_end] = (
                    child_real + 1j * child_imag
                )

            # 3. Mutation: Multiplicative + small additive perturbation (escapes 0)
            if mutation_size > 0:
                mut_candidates = src_solutions[
                    rng.integers(0, data_size, mutation_size)
                ]
                noise_real = rng.normal(
                    0.0, options.mutation_strength, mutation_size
                )
                noise_imag = rng.normal(
                    0.0, options.mutation_strength, mutation_size
                )
                add_real = rng.normal(0.0, additive_std, mutation_size)
                add_imag = rng.normal(0.0, additive_std, mutation_size)

                dst_solutions[idx_cross_end:idx_mut_end] = (
                    mut_candidates.real * (1.0 + noise_real) + add_real
                ) + 1j * (mut_candidates.imag * (1.0 + noise_imag) + add_imag)

            # 4. New Randoms
            if random_size > 0:
                rand_real = rng.uniform(min_r, max_r, random_size)
                rand_imag = rng.uniform(min_r, max_r, random_size)
                dst_solutions[idx_mut_end:] = rand_real + 1j * rand_imag

            src_solutions, dst_solutions = dst_solutions, src_solutions

        # Verify candidates against the untouched original polynomial
        _calculate_ranks_complex_numba(
            src_solutions, coeffs_complex, eval_y, ranks
        )
        round_roots = _finalize_roots(
            src_solutions,
            ranks,
            norm_coeffs,
            norm_y,
            options,
            is_complex=True,
            bound=bound,
        )

        if not use_deflation:
            return round_roots

        new_roots = [
            complex(r)
            for r in round_roots
            if all(
                abs(complex(r) - prev) > cluster_tol
                for prev in accumulated_roots
            )
        ]
        if not new_roots:
            break
        accumulated_roots.extend(new_roots)
        if len(accumulated_roots) >= degree:
            break

    return _finalize_deflated_roots(
        accumulated_roots,
        norm_coeffs,
        norm_y,
        options.root_precision,
        is_complex=True,
    )


def solve_x_cuda(
    coefficients: np.ndarray, y_val: float, options: GA_Options
) -> np.ndarray:
    """Real-valued genetic algorithm solver using CuPy (GPU/CUDA)."""
    data_size = options.data_size
    if data_size <= 0:
        return np.array([], dtype=np.float64)

    norm_coeffs, norm_y = _normalize_polynomial(coefficients, y_val)
    is_complex_coeffs = bool(np.iscomplexobj(norm_coeffs))

    elite_size = int(data_size * options.elite_ratio)
    crossover_size = int(data_size * options.crossover_ratio)
    mutation_size = int(data_size * options.mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound
    additive_std = options.mutation_strength * 1e-2 * max(1.0, bound)

    polish = bool(getattr(options, "polish", True))
    use_deflation = bool(getattr(options, "deflate", False)) and not polish
    degree = max(1, len(coefficients) - 1)
    max_rounds = degree if use_deflation else 1
    pole_eps = cupy.float64(max(1e-7, 0.5 * (10.0 ** (-options.root_precision))))
    cluster_tol = 10.0 ** (-options.root_precision)

    rng = (
        cupy.random.RandomState(options.seed)
        if options.seed is not None
        else cupy.random
    )

    d_dst_solutions = cupy.empty(data_size, dtype=cupy.float64)
    d_ranks = cupy.empty(data_size, dtype=cupy.float64)

    num_coeffs = len(norm_coeffs)
    device = cupy.cuda.Device()
    max_shared_mem = device.attributes['MaxSharedMemoryPerBlock']

    deflated_gpu = None
    if is_complex_coeffs:
        coeffs_complex = norm_coeffs.astype(np.complex128, copy=False)
        d_coeffs_real = cupy.array(coeffs_complex.real, dtype=cupy.float64)
        d_coeffs_imag = cupy.array(coeffs_complex.imag, dtype=cupy.float64)
        d_imag_zeros = cupy.zeros(data_size, dtype=cupy.float64)
        y_complex = complex(norm_y)
        d_y_real = cupy.float64(y_complex.real)
        d_y_imag = cupy.float64(y_complex.imag)
        required_shared_mem_bytes = num_coeffs * 16

        if required_shared_mem_bytes > max_shared_mem:
            deg_warn = max(0, num_coeffs - 1)
            warnings.warn(
                f"Polynomial degree ({deg_warn}) exceeds GPU Shared Memory limit "
                f"({max_shared_mem} bytes). Falling back to Global Memory (slower).",
                UserWarning,
            )
            fitness_gpu = _get_cuda_kernel('fitness_kernel_complex')
            kwargs: dict[str, Any] = {}
        else:
            fitness_gpu = _get_cuda_kernel('fitness_kernel_complex_shared')
            kwargs = {'shared_mem': required_shared_mem_bytes}
        if use_deflation:
            deflated_gpu = _get_cuda_kernel('fitness_kernel_complex_deflated')
    else:
        d_coefficients = cupy.array(norm_coeffs, dtype=cupy.float64)
        d_y_val = cupy.float64(float(norm_y.real))
        required_shared_mem_bytes = num_coeffs * 8

        if required_shared_mem_bytes > max_shared_mem:
            deg_warn = max(0, num_coeffs - 1)
            warnings.warn(
                f"Polynomial degree ({deg_warn}) exceeds GPU Shared Memory limit "
                f"({max_shared_mem} bytes). Falling back to Global Memory (slower).",
                UserWarning,
            )
            fitness_gpu = _get_cuda_kernel('fitness_kernel')
            kwargs = {}
        else:
            fitness_gpu = _get_cuda_kernel('fitness_kernel_shared')
            kwargs = {'shared_mem': required_shared_mem_bytes}
        if use_deflation:
            deflated_gpu = _get_cuda_kernel('fitness_kernel_deflated')

    threads_per_block = 512
    blocks_per_grid = (data_size + threads_per_block - 1) // threads_per_block

    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    def _run_fitness(
        d_solutions: Any,
        d_found_real: Any = None,
        d_found_imag: Any = None,
        num_found: int = 0,
    ) -> None:
        if num_found > 0 and deflated_gpu is not None:
            if is_complex_coeffs:
                deflated_gpu(
                    (blocks_per_grid,),
                    (threads_per_block,),
                    (
                        d_coeffs_real,
                        d_coeffs_imag,
                        num_coeffs,
                        d_solutions,
                        d_imag_zeros,
                        d_ranks,
                        data_size,
                        d_y_real,
                        d_y_imag,
                        d_found_real,
                        d_found_imag,
                        num_found,
                        pole_eps,
                    ),
                )
            else:
                deflated_gpu(
                    (blocks_per_grid,),
                    (threads_per_block,),
                    (
                        d_coefficients,
                        num_coeffs,
                        d_solutions,
                        d_ranks,
                        data_size,
                        d_y_val,
                        d_found_real,
                        num_found,
                        pole_eps,
                    ),
                )
        elif is_complex_coeffs:
            fitness_gpu(
                (blocks_per_grid,),
                (threads_per_block,),
                (
                    d_coeffs_real,
                    d_coeffs_imag,
                    num_coeffs,
                    d_solutions,
                    d_imag_zeros,
                    d_ranks,
                    data_size,
                    d_y_real,
                    d_y_imag,
                ),
                **kwargs,
            )
        else:
            fitness_gpu(
                (blocks_per_grid,),
                (threads_per_block,),
                (
                    d_coefficients,
                    num_coeffs,
                    d_solutions,
                    d_ranks,
                    data_size,
                    d_y_val,
                ),
                **kwargs,
            )

    accumulated_roots: list[float] = []
    for _ in range(max_rounds):
        d_src_solutions = rng.uniform(
            min_r, max_r, data_size, dtype=cupy.float64
        )
        num_found = len(accumulated_roots)
        if num_found > 0:
            d_found_real = cupy.array(accumulated_roots, dtype=cupy.float64)
            d_found_imag = (
                cupy.zeros(num_found, dtype=cupy.float64)
                if is_complex_coeffs
                else None
            )
        else:
            d_found_real = None
            d_found_imag = None

        for _ in range(options.num_of_generations):
            _run_fitness(d_src_solutions, d_found_real, d_found_imag, num_found)

            if elite_size > 0 or crossover_size > 0 or mutation_size > 0:
                sorted_indices = cupy.argsort(-d_ranks)
                d_sorted_src_solutions = d_src_solutions[sorted_indices]

            # 1. Elitism
            if elite_size > 0:
                d_dst_solutions[:idx_elite_end] = d_sorted_src_solutions[
                    :elite_size
                ]

            # 2. Crossover
            if crossover_size > 0:
                parent_pool_size = max(
                    1,
                    min(data_size, int(data_size * options.selection_percentile)),
                )
                p1_indices = rng.randint(0, parent_pool_size, crossover_size)
                p2_indices = rng.randint(0, parent_pool_size, crossover_size)
                d_p1 = d_sorted_src_solutions[p1_indices]
                d_p2 = d_sorted_src_solutions[p2_indices]

                alpha = options.blend_alpha
                diff = d_p2 - d_p1
                u = rng.uniform(-alpha, 1.0 + alpha, crossover_size)
                d_dst_solutions[idx_elite_end:idx_cross_end] = d_p1 + (u * diff)

            # 3. Mutation: Multiplicative + small additive perturbation (escapes x=0)
            if mutation_size > 0:
                mutation_indices = rng.randint(0, data_size, mutation_size)
                d_mutation_candidates = d_sorted_src_solutions[mutation_indices]
                noise = rng.normal(
                    0.0, options.mutation_strength, mutation_size
                )
                additive_noise = rng.normal(0.0, additive_std, mutation_size)
                d_dst_solutions[idx_cross_end:idx_mut_end] = (
                    d_mutation_candidates * (1.0 + noise) + additive_noise
                )

            # 4. New Randoms
            if random_size > 0:
                d_dst_solutions[idx_mut_end:] = rng.uniform(
                    min_r, max_r, random_size, dtype=cupy.float64
                )

            d_src_solutions, d_dst_solutions = d_dst_solutions, d_src_solutions

        # Verify final population against untouched original polynomial
        _run_fitness(d_src_solutions, None, None, 0)

        selected_indices = _select_cuda_final_indices(
            d_ranks, data_size, num_coeffs, options
        )
        if selected_indices.size == 0:
            round_roots = np.array([], dtype=np.float64)
        else:
            candidates_cpu = d_src_solutions[selected_indices].get()
            ranks_cpu = d_ranks[selected_indices].get()
            round_roots = _finalize_roots(
                candidates_cpu,
                ranks_cpu,
                norm_coeffs,
                norm_y,
                options,
                is_complex=False,
                bound=bound,
            )

        if not use_deflation:
            return round_roots

        new_roots = [
            float(r)
            for r in round_roots
            if all(abs(float(r) - prev) > cluster_tol for prev in accumulated_roots)
        ]
        if not new_roots:
            break
        accumulated_roots.extend(new_roots)
        if len(accumulated_roots) >= degree:
            break

    return _finalize_deflated_roots(
        accumulated_roots,
        norm_coeffs,
        norm_y,
        options.root_precision,
        is_complex=False,
    )


def solve_complex_cuda(
    coefficients: np.ndarray, y_val: complex, options: GA_Options
) -> np.ndarray:
    """Complex-plane genetic algorithm solver using CuPy (GPU/CUDA)."""
    data_size = options.data_size
    if data_size <= 0:
        return np.array([], dtype=np.complex128)

    norm_coeffs, norm_y = _normalize_polynomial(coefficients, y_val)

    elite_size = int(data_size * options.elite_ratio)
    crossover_size = int(data_size * options.crossover_ratio)
    mutation_size = int(data_size * options.mutation_ratio)
    random_size = data_size - elite_size - crossover_size - mutation_size

    coeffs = norm_coeffs.astype(np.complex128, copy=False)
    d_coeffs_real = cupy.array(coeffs.real, dtype=cupy.float64)
    d_coeffs_imag = cupy.array(coeffs.imag, dtype=cupy.float64)

    y_complex = complex(norm_y)
    d_y_real = cupy.float64(y_complex.real)
    d_y_imag = cupy.float64(y_complex.imag)

    bound = _get_cauchy_bound(coefficients, y_val)
    min_r = -bound
    max_r = bound
    additive_std = options.mutation_strength * 1e-2 * max(1.0, bound)

    polish = bool(getattr(options, "polish", True))
    use_deflation = bool(getattr(options, "deflate", False)) and not polish
    degree = max(1, len(coefficients) - 1)
    max_rounds = degree if use_deflation else 1
    pole_eps = cupy.float64(max(1e-7, 0.5 * (10.0 ** (-options.root_precision))))
    cluster_tol = 10.0 ** (-options.root_precision)

    rng = (
        cupy.random.RandomState(options.seed)
        if options.seed is not None
        else cupy.random
    )

    d_dst_real = cupy.empty(data_size, dtype=cupy.float64)
    d_dst_imag = cupy.empty(data_size, dtype=cupy.float64)
    d_ranks = cupy.empty(data_size, dtype=cupy.float64)

    num_coeffs = len(coeffs)
    required_shared_mem_bytes = num_coeffs * 16

    device = cupy.cuda.Device()
    max_shared_mem = device.attributes['MaxSharedMemoryPerBlock']

    if required_shared_mem_bytes > max_shared_mem:
        deg_warn = max(0, num_coeffs - 1)
        warnings.warn(
            f"Polynomial degree ({deg_warn}) exceeds GPU Shared Memory limit "
            f"({max_shared_mem} bytes). Falling back to Global Memory (slower).",
            UserWarning,
        )
        fitness_gpu = _get_cuda_kernel('fitness_kernel_complex')
        kwargs: dict[str, Any] = {}
    else:
        fitness_gpu = _get_cuda_kernel('fitness_kernel_complex_shared')
        kwargs = {'shared_mem': required_shared_mem_bytes}

    deflated_gpu = (
        _get_cuda_kernel('fitness_kernel_complex_deflated')
        if use_deflation
        else None
    )

    threads_per_block = 512
    blocks_per_grid = (data_size + threads_per_block - 1) // threads_per_block

    idx_elite_end = elite_size
    idx_cross_end = idx_elite_end + crossover_size
    idx_mut_end = idx_cross_end + mutation_size

    def _run_fitness(
        d_real: Any,
        d_imag: Any,
        d_found_real: Any = None,
        d_found_imag: Any = None,
        num_found: int = 0,
    ) -> None:
        if num_found > 0 and deflated_gpu is not None:
            deflated_gpu(
                (blocks_per_grid,),
                (threads_per_block,),
                (
                    d_coeffs_real,
                    d_coeffs_imag,
                    num_coeffs,
                    d_real,
                    d_imag,
                    d_ranks,
                    data_size,
                    d_y_real,
                    d_y_imag,
                    d_found_real,
                    d_found_imag,
                    num_found,
                    pole_eps,
                ),
            )
        else:
            fitness_gpu(
                (blocks_per_grid,),
                (threads_per_block,),
                (
                    d_coeffs_real,
                    d_coeffs_imag,
                    num_coeffs,
                    d_real,
                    d_imag,
                    d_ranks,
                    data_size,
                    d_y_real,
                    d_y_imag,
                ),
                **kwargs,
            )

    accumulated_roots: list[complex] = []
    for _ in range(max_rounds):
        # Structure-of-Arrays (SoA) split buffers avoid per-generation
        # ascontiguousarray copies before launching the CUDA kernel.
        d_src_real = rng.uniform(min_r, max_r, data_size, dtype=cupy.float64)
        d_src_imag = rng.uniform(min_r, max_r, data_size, dtype=cupy.float64)
        num_found = len(accumulated_roots)
        if num_found > 0:
            found_np = np.array(accumulated_roots, dtype=np.complex128)
            d_found_real = cupy.array(found_np.real, dtype=cupy.float64)
            d_found_imag = cupy.array(found_np.imag, dtype=cupy.float64)
        else:
            d_found_real = None
            d_found_imag = None

        for _ in range(options.num_of_generations):
            _run_fitness(
                d_src_real, d_src_imag, d_found_real, d_found_imag, num_found
            )

            if elite_size > 0 or crossover_size > 0 or mutation_size > 0:
                sorted_indices = cupy.argsort(-d_ranks)
                d_sorted_real = d_src_real[sorted_indices]
                d_sorted_imag = d_src_imag[sorted_indices]

            # 1. Elitism
            if elite_size > 0:
                d_dst_real[:idx_elite_end] = d_sorted_real[:elite_size]
                d_dst_imag[:idx_elite_end] = d_sorted_imag[:elite_size]

            # 2. Crossover: 2D Blend Crossover (BLX-alpha)
            if crossover_size > 0:
                parent_pool_size = max(
                    1,
                    min(data_size, int(data_size * options.selection_percentile)),
                )
                p1_indices = rng.randint(0, parent_pool_size, crossover_size)
                p2_indices = rng.randint(0, parent_pool_size, crossover_size)

                p1_real = d_sorted_real[p1_indices]
                p1_imag = d_sorted_imag[p1_indices]
                diff_real = d_sorted_real[p2_indices] - p1_real
                diff_imag = d_sorted_imag[p2_indices] - p1_imag

                alpha = options.blend_alpha
                u_real = rng.uniform(-alpha, 1.0 + alpha, crossover_size)
                u_imag = rng.uniform(-alpha, 1.0 + alpha, crossover_size)

                d_dst_real[idx_elite_end:idx_cross_end] = p1_real + (
                    u_real * diff_real
                )
                d_dst_imag[idx_elite_end:idx_cross_end] = p1_imag + (
                    u_imag * diff_imag
                )

            # 3. Mutation: Multiplicative + small additive perturbation (escapes 0)
            if mutation_size > 0:
                mut_indices = rng.randint(0, data_size, mutation_size)
                mut_real = d_sorted_real[mut_indices]
                mut_imag = d_sorted_imag[mut_indices]

                noise_real = rng.normal(
                    0.0, options.mutation_strength, mutation_size
                )
                noise_imag = rng.normal(
                    0.0, options.mutation_strength, mutation_size
                )
                add_real = rng.normal(0.0, additive_std, mutation_size)
                add_imag = rng.normal(0.0, additive_std, mutation_size)

                d_dst_real[idx_cross_end:idx_mut_end] = (
                    mut_real * (1.0 + noise_real) + add_real
                )
                d_dst_imag[idx_cross_end:idx_mut_end] = (
                    mut_imag * (1.0 + noise_imag) + add_imag
                )

            # 4. Random Injection
            if random_size > 0:
                d_dst_real[idx_mut_end:] = rng.uniform(
                    min_r, max_r, random_size, dtype=cupy.float64
                )
                d_dst_imag[idx_mut_end:] = rng.uniform(
                    min_r, max_r, random_size, dtype=cupy.float64
                )

            d_src_real, d_dst_real = d_dst_real, d_src_real
            d_src_imag, d_dst_imag = d_dst_imag, d_src_imag

        # Verify final population against untouched original polynomial
        _run_fitness(d_src_real, d_src_imag, None, None, 0)

        selected_indices = _select_cuda_final_indices(
            d_ranks, data_size, num_coeffs, options
        )
        if selected_indices.size == 0:
            round_roots = np.array([], dtype=np.complex128)
        else:
            candidates_cpu = (
                d_src_real[selected_indices].get()
                + 1j * d_src_imag[selected_indices].get()
            )
            ranks_cpu = d_ranks[selected_indices].get()
            round_roots = _finalize_roots(
                candidates_cpu,
                ranks_cpu,
                norm_coeffs,
                norm_y,
                options,
                is_complex=True,
                bound=bound,
            )

        if not use_deflation:
            return round_roots

        new_roots = [
            complex(r)
            for r in round_roots
            if all(
                abs(complex(r) - prev) > cluster_tol
                for prev in accumulated_roots
            )
        ]
        if not new_roots:
            break
        accumulated_roots.extend(new_roots)
        if len(accumulated_roots) >= degree:
            break

    return _finalize_deflated_roots(
        accumulated_roots,
        norm_coeffs,
        norm_y,
        options.root_precision,
        is_complex=True,
    )
