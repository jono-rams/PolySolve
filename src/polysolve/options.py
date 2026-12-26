from dataclasses import dataclass
from typing import Optional
import warnings


@dataclass
class GA_Options:
    """
    Configuration options for the genetic algorithm used to find function roots.

    Attributes:
        min_range (float): The minimum value for the initial random solutions.
                           Default: 0.0
        max_range (float): The maximum value for the initial random solutions.
                           Default: 0.0
        num_of_generations (int): The number of iterations the algorithm will run.
                                  Default: 10
        data_size (int): The total number of solutions (population size)
                         generated in each generation. Default: 100000
        mutation_strength (float): The percentage (e.g., 0.01 for 1%) by which
                                   a solution is mutated. Default: 0.01
        elite_ratio (float): The percentage (e.g., 0.05 for 5%) of the *best*
                             solutions to carry over to the next generation
                             unchanged (elitism). Default: 0.05
        crossover_ratio (float): The percentage (e.g., 0.45 for 45%) of the next
                                 generation to be created by "breeding" two
                                 solutions from the parent pool. Default: 0.45
        mutation_ratio (float): The percentage (e.g., 0.40 for 40%) of the next
                                generation to be created by mutating solutions
                                from the parent pool. Default: 0.40
        selection_percentile (float): The top percentage (e.g., 0.66 for 66%)
                                      of solutions to use as the parent pool
                                      for crossover. A smaller value speeds
                                      up single-root convergence; a larger
                                      value helps find multiple roots.
                                      Default: 0.66
        blend_alpha (float): The expansion factor for Blend Crossover (BLX-alpha).
                             0.0 = average crossover (no expansion).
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
    """

    min_range: float = 0.0  # Returned for backwards compatibility even though it's no longer used
    max_range: float = 0.0  # Returned for backwards compatibility even though it's no longer used
    num_of_generations: int = 10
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

    def __post_init__(self) -> None:
        """Validates the GA options after initialization."""
        total_ratio = self.elite_ratio + self.crossover_ratio + self.mutation_ratio
        if total_ratio > 1.0:
            raise ValueError(
                f"The sum of elite_ratio, crossover_ratio, and mutation_ratio must be <= 1.0, but got {total_ratio}"
            )
        if any(r < 0 for r in [self.elite_ratio, self.crossover_ratio, self.mutation_ratio]):
            raise ValueError("GA ratios cannot be negative.")
        if not (0 < self.selection_percentile <= 1.0):
            raise ValueError(
                f"selection_percentile must be between 0 (exclusive) and 1.0 (inclusive), but got {self.selection_percentile}"
            )
        if self.blend_alpha < 0:
            raise ValueError(
                f"blend_alpha cannot be negative, but got {self.blend_alpha}"
            )
        if self.root_precision > 15:
            warnings.warn(
                f"root_precision={self.root_precision} is greater than 15. "
                "This demands an accuracy that is likely impossible for standard "
                "64-bit floats (float64), which are limited to 15-16 significant digits. "
                "The solver may fail to find any roots.",
                UserWarning,
                stacklevel=2,
            )
        if self.min_range != 0.0 or self.max_range != 0.0:
            warnings.warn(
                "The 'min_range' and 'max_range' parameters are deprecated and will be ignored. "
                "Search bounds are now automatically calculated using Cauchy's bound.",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.seed is not None:
            if (
                isinstance(self.seed, bool)
                or not isinstance(self.seed, int)
                or self.seed < 0
            ):
                raise ValueError(
                    f"seed must be a non-negative integer or None, but got {self.seed!r}"
                )
