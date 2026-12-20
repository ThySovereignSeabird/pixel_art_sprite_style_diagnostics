"""
(3) Reference comparison

================================
"""
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from sprite_style_diagnostics.pipeline import a1_threshold_filtration as a1, a2_contrast_connectivity as a2


@dataclass(slots=True)
class ReferenceComparison:
    """Mean pairwise connectivity distance to a reference set."""
    energy: float
    distances: np.ndarray
    comparisons: list[a2.ConnectivityComparison]

def compare_reference_set(
    query: a1.FiltrationResult,
    references: Sequence[a1.FiltrationResult],
    *,
    contrast_ceiling: float,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> ReferenceComparison:
    """
    Reference-conditioned energy: mean pairwise connectivity distance. Lower means closer.
    """
    references = list(references)
    if not references:
        raise ValueError("Reference set cannot be empty.")

    comparisons = [
        a2.compare_connectivity(
            query,
            reference,
            contrast_ceiling=contrast_ceiling,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        for reference in references
    ]

    distances = np.array([
        comparison.distance for comparison in comparisons
    ])

    return ReferenceComparison(
        energy=float(distances.mean()),
        distances=distances,
        comparisons=comparisons,
    )
