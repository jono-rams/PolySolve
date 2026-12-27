from dataclasses import dataclass
import math
from typing import Optional
import warnings

_RATIO_SUM_TOLERANCE = 1e-12


def _validate_int(name: str, value: object, min_value: int) -> None:
    """Validate that a field is a non-boolean int >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(
            f"{name} must be an integer >= {min_value}, but got {value!r}."
        )


def _validate_finite_real(name: str, value: object) -> float:
    """Validate that a field is a non-boolean finite int or float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{name} must be a finite real number, but got {value!r}."
        )
    return float(value)


def _validate_bool(name: str, value: object) -> None:
    """Validate that a field is strictly a bool."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, but got {value!r}.")


@dataclass
class GA_Options:
    """
    Configuration options for the genetic algorithm used to find function roots.

    Attributes:
        num_of_generations (int): The number of iterations the algorithm will run.
                                  Default: 25
        data_size (int): The total number of solutions (population size)
                         generated in each generation. Default: 100000
        mutation_strength (float): The standard deviation of multiplicative
                                   Gaussian mutation (e.g., 0.01 for 1%).
                                   Default: 0.01
        elite_ratio (float): The fraction (e.g., 0.05 for 5%) of the *best*
                             solutions to carry over to the next generation
                             unchanged (elitism). Default: 0.05
        crossover_ratio (float): The fraction (e.g., 0.45 for 45%) of the next
                                 generation to be created by breeding two
                                 solutions from the parent pool. Default: 0.45
        mutation_ratio (float): The fraction (e.g., 0.40 for 40%) of the next
                                generation to be created by mutating solutions
                                from the population. Default: 0.40
        selection_percentile (float): The top fraction (e.g., 0.66 for 66%)
                                      of solutions to use as the parent pool
                                      for crossover. A smaller value speeds
                                      up single-root convergence; a larger
                                      value helps find multiple roots.
                                      Default: 0.66
        blend_alpha (float): The expansion factor for Blend Crossover (BLX-alpha).
                             0.0 = interpolation crossover (no expansion).
                             0.5 = 50% expansion beyond the parent range.
                             Default: 0.5
        root_precision (int): The number of decimal places to round roots to
                              when clustering. A smaller number (e.g., 3)
                              groups roots more aggressively. A larger number
                              (e.g., 7) is more precise but may return
                              multiple near-identical roots. Default: 5
        find_complex (bool): Whether to find complex roots as well. Default: True
        seed (Optional[int]): Optional non-negative integer seed for
                              reproducible genetic algorithm runs. When None
                              (default), fresh unseeded randomness is used.
        polish (bool): Whether to apply local Aberth-Ehrlich / Newton
                       refinement after the genetic algorithm finishes.
                       Set to False for pure-GA benchmarks. Default: True
        deflate (bool): When True and polish=False, enables iterative pure-GA
                        rounds using implicit Maehly deflation
                        (|P(x) - y| / prod(|x - r_j|)) without mutating
                        coefficients. Silently treated as a no-op when
                        polish=True (Aberth-Ehrlich already performs
                        simultaneous implicit deflation). Default: False
    """

    num_of_generations: int = 25
    data_size: int = 100000
    mutation_strength: float = 0.01
    elite_ratio: float = 0.05
    crossover_ratio: float = 0.45
    mutation_ratio: float = 0.40
    selection_percentile: float = 0.66
    blend_alpha: float = 0.5
    root_precision: int = 5
    find_complex: bool = True
    seed: Optional[int] = None
    polish: bool = True
    deflate: bool = False

    def __post_init__(self) -> None:
        """Validates all GA options after initialization."""
        _validate_int("num_of_generations", self.num_of_generations, 1)
        _validate_int("data_size", self.data_size, 1)

        mutation_strength = _validate_finite_real(
            "mutation_strength", self.mutation_strength
        )
        if mutation_strength < 0.0:
            raise ValueError(
                f"mutation_strength cannot be negative, but got {self.mutation_strength!r}."
            )

        elite_ratio = _validate_finite_real("elite_ratio", self.elite_ratio)
        crossover_ratio = _validate_finite_real(
            "crossover_ratio", self.crossover_ratio
        )
        mutation_ratio = _validate_finite_real(
            "mutation_ratio", self.mutation_ratio
        )
        if elite_ratio < 0.0 or crossover_ratio < 0.0 or mutation_ratio < 0.0:
            raise ValueError("GA ratios cannot be negative.")

        total_ratio = elite_ratio + crossover_ratio + mutation_ratio
        if not math.isfinite(total_ratio) or total_ratio > 1.0 + _RATIO_SUM_TOLERANCE:
            raise ValueError(
                "The sum of elite_ratio, crossover_ratio, and mutation_ratio "
                f"must be <= 1.0, but got {total_ratio}."
            )

        selection_percentile = _validate_finite_real(
            "selection_percentile", self.selection_percentile
        )
        if not (0.0 < selection_percentile <= 1.0):
            raise ValueError(
                "selection_percentile must be between 0 (exclusive) and 1.0 "
                f"(inclusive), but got {self.selection_percentile!r}."
            )

        blend_alpha = _validate_finite_real("blend_alpha", self.blend_alpha)
        if blend_alpha < 0.0:
            raise ValueError(
                f"blend_alpha cannot be negative, but got {self.blend_alpha!r}."
            )

        _validate_int("root_precision", self.root_precision, 0)
        if self.root_precision > 15:
            warnings.warn(
                f"root_precision={self.root_precision} is greater than 15. "
                "This demands an accuracy that is likely impossible for standard "
                "64-bit floats (float64), which are limited to 15-16 significant digits. "
                "The solver may fail to find any roots.",
                UserWarning,
                stacklevel=2,
            )

        _validate_bool("find_complex", self.find_complex)
        _validate_bool("polish", self.polish)
        _validate_bool("deflate", self.deflate)

        if self.seed is not None:
            _validate_int("seed", self.seed, 0)


GAOptions = GA_Options
