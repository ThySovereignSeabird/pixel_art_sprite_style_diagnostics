"""
(2) Contrast-connectivity comparison

Compare the internal contrast-connectivity relationships of two sprites,
without requiring their foreground pixels to occupy corresponding raster
positions.

One shared soft correspondence P compares BOTH:
    - side connectivity: b4
    - side-and-corner connectivity: b8

For uniform foreground masses a and b:

    P >= 0
    P @ 1 = a
    P.T @ 1 = b

Objective:

    D(X, Y) = approximately min_P

        1/2 * sum_{i,j,r,s} P[i,r] P[j,s]
            * (B4_X[i,j] - B4_Y[r,s])**2

      + 1/2 * sum_{i,j,r,s} P[i,r] P[j,s]
            * (B8_X[i,j] - B8_Y[r,s])**2

This is a multi-relation squared-loss Gromov-Wasserstein objective.

Important:
- It compares contrast connectivity, not complete chromatic style.
- No spatial-coordinate matching or palette-color matching is included.
- Optimization is nonconvex; returned distances are approximate.
- A shared finite contrast ceiling represents disconnected pairs.
- No per-sprite contrast normalization is performed.
"""

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import ot

from sprite_style_diagnostics.pipeline import a1_threshold_filtration as a1


@dataclass(slots=True)
class ConnectivityComparison:
    """Comparison of two sprites under one shared correspondence."""
    distance: float
    loss4: float
    loss8: float

    coupling: np.ndarray       # (N_X, N_Y); total mass = 1
    source_mass: np.ndarray   # (N_X,)
    target_mass: np.ndarray   # (N_Y,)

    source_coords: np.ndarray
    target_coords: np.ndarray

    loss_history: np.ndarray
    iterations: int
    converged: bool
    final_gap: float
    contrast_ceiling: float

    @property
    def source_to_target(self) -> np.ndarray:
        """
        Conditional target distribution for each source pixel.

        Unlike coupling, each row sums to 1.
        This is a soft correspondence, not a pixel error map.
        """
        return self.coupling / self.source_mass[:, None]


@dataclass(slots=True)
class ReferenceComparison:
    """Mean pairwise connectivity distance to a reference set."""

    energy: float
    distances: np.ndarray
    comparisons: list[ConnectivityComparison]


@dataclass(slots=True)
class _Prepared:
    matrices: tuple[np.ndarray, np.ndarray]
    mass: np.ndarray
    coords: np.ndarray

def _prepare(
    result: a1.FiltrationResult,
    contrast_ceiling: float,
) -> _Prepared:
    """
    Validate matrices and replace disconnected-pair infinities with
    the shared ceiling.

    Finite connections must be STRICTLY below that ceiling.
    """
    coords = np.asarray(result.fg_coords)
    n = len(coords)

    if n == 0:
        raise ValueError("Cannot compare an empty foreground.")
    if coords.shape != (n, 2):
        raise ValueError("fg_coords must have shape (N, 2).")

    matrices = []

    for name in ("b4", "b8"):
        matrix = np.asarray(getattr(result, name), dtype=np.float64)

        if matrix.shape != (n, n):
            raise ValueError(f"{name} must have shape ({n}, {n}).")
        if np.isnan(matrix).any() or np.isneginf(matrix).any():
            raise ValueError(f"{name} contains NaN or negative infinity.")
        if np.any(matrix < 0):
            raise ValueError(f"{name} contains negative distances.")
        if not np.allclose(matrix, matrix.T, atol=1e-8, rtol=1e-6):
            raise ValueError(f"{name} is not symmetric.")
        if not np.allclose(np.diag(matrix), 0.0, atol=1e-8):
            raise ValueError(f"{name} must have a zero diagonal.")

        finite = matrix[np.isfinite(matrix)]
        if finite.size and finite.max() >= contrast_ceiling:
            raise ValueError(
                f"{name} has finite values >= contrast_ceiling. "
                "Use one shared ceiling strictly above admissible "
                "finite contrast values."
            )

        capped = matrix.copy()
        capped[np.isposinf(capped)] = contrast_ceiling
        matrices.append(capped)

    b4, b8 = matrices
    if np.any(b8 > b4 + 1e-7):
        raise ValueError(
            "Expected b8 <= b4: adding diagonal paths cannot "
            "increase bottleneck connection values."
        )

    return _Prepared(
        matrices=(b4, b8),
        mass=np.full(n, 1.0 / n, dtype=np.float64),
        coords=coords.copy(),
    )


class _Objective:
    """
    Efficient squared-loss GW objective. Avoids constructing an N_X x N_X x N_Y x N_Y tensor.
    """

    def __init__(self, source: _Prepared, target: _Prepared):
        self.pairs = list(zip(source.matrices, target.matrices))
        self.constants = []

        a = source.mass
        b = target.mass

        for cx, cy in self.pairs:
            # Constants valid for couplings with prescribed marginals.
            const = (
                ((cx * cx) @ a)[:, None]
                + ((cy * cy) @ b)[None, :]
            )
            self.constants.append(const)

    def relation_losses(self, coupling: np.ndarray) -> np.ndarray:
        losses = []

        for (cx, cy), const in zip(self.pairs, self.constants):
            cross = cx @ coupling @ cy.T
            loss = np.sum((const - 2.0 * cross) * coupling)
            losses.append(float(loss))

        return np.asarray(losses) * 0.5

    def value(self, coupling: np.ndarray) -> float:
        # Equal weighting, same units, same shared correspondence.
        return float(self.relation_losses(coupling).mean())

    def gradient(self, coupling: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(coupling)

        for (cx, cy), const in zip(self.pairs, self.constants):
            gradient += 2.0 * const - 4.0 * (
                cx @ coupling @ cy.T
            )

        return gradient / len(self.pairs) * 0.5

    def quadratic_coefficient(self, direction: np.ndarray) -> float:
        """
        Coefficient A in:
            f(P + step*D) = f(P) + step*B + step**2*A

        The direction has zero row and column sums because it is
        the difference between two feasible couplings.
        """
        coefficients = [
            -2.0 * np.sum(
                direction * (cx @ direction @ cy.T)
            )
            for cx, cy in self.pairs
        ]
        return float(np.mean(coefficients)) * 0.5


def _validate_initial_coupling(
    coupling: np.ndarray,
    source_mass: np.ndarray,
    target_mass: np.ndarray,
) -> np.ndarray:
    coupling = np.asarray(coupling, dtype=np.float64).copy()

    expected = (len(source_mass), len(target_mass))
    if coupling.shape != expected:
        raise ValueError(f"initial_coupling must have shape {expected}.")
    if not np.isfinite(coupling).all() or np.any(coupling < 0):
        raise ValueError("initial_coupling must be finite and nonnegative.")
    if not np.allclose(
        coupling.sum(axis=1), source_mass, atol=1e-8
    ):
        raise ValueError("initial_coupling has incorrect source marginals.")
    if not np.allclose(
        coupling.sum(axis=0), target_mass, atol=1e-8
    ):
        raise ValueError("initial_coupling has incorrect target marginals.")

    return coupling


def _compare_prepared(
    source: _Prepared,
    target: _Prepared,
    contrast_ceiling: float,
    *,
    max_iterations: int,
    tolerance: float,
    initial_coupling: np.ndarray | None,
) -> ConnectivityComparison:
    a, b = source.mass, target.mass

    # Independent coupling: no assumed pixel correspondence.
    coupling = (
        np.outer(a, b)
        if initial_coupling is None
        else _validate_initial_coupling(initial_coupling, a, b)
    )

    objective = _Objective(source, target)
    history = [objective.value(coupling)]
    iterations = 0

    # Numerical convergence scale, not a normalization of the representation.
    gap_tolerance = tolerance * contrast_ceiling**2

    for _ in range(max_iterations):
        gradient = objective.gradient(coupling)

        # Frank-Wolfe linear subproblem:
        # minimize <gradient, Q> over feasible transport couplings.
        proposal = ot.emd(
            a,
            b,
            gradient,
            numItermax=100000,
        )
        direction = proposal - coupling

        linear = float(np.sum(gradient * direction))
        gap = max(0.0, -linear)

        if gap <= gap_tolerance:
            break

        quadratic = objective.quadratic_coefficient(direction)

        # Exact line search for the quadratic along this feasible segment.
        candidates = [0.0, 1.0]
        if quadratic > 0:
            candidates.append(
                float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0))
            )

        changes = [
            linear * step + quadratic * step**2
            for step in candidates
        ]
        step = candidates[int(np.argmin(changes))]

        if step == 0.0:
            break

        coupling = coupling + step * direction
        history.append(objective.value(coupling))
        iterations += 1

    # Recompute the stationarity gap at the returned coupling.
    gradient = objective.gradient(coupling)
    proposal = ot.emd(a, b, gradient, numItermax=100000)
    final_gap = max(
        0.0,
        float(np.sum(gradient * (coupling - proposal))),
    )

    losses = objective.relation_losses(coupling)

    # Squared losses are mathematically nonnegative; clamp roundoff only.
    if np.min(losses) < -1e-8 * contrast_ceiling**2:
        raise RuntimeError("Unexpected negative GW loss.")
    losses = np.maximum(losses, 0.0)

    return ConnectivityComparison(
        distance=float(losses.mean()),
        loss4=float(losses[0]),
        loss8=float(losses[1]),
        coupling=coupling,
        source_mass=a.copy(),
        target_mass=b.copy(),
        source_coords=source.coords,
        target_coords=target.coords,
        loss_history=np.asarray(history),
        iterations=iterations,
        converged=final_gap <= gap_tolerance,
        final_gap=final_gap,
        contrast_ceiling=contrast_ceiling,
    )


def compare_connectivity(
    source: a1.FiltrationResult,
    target: a1.FiltrationResult,
    *,
    contrast_ceiling: float = 1.5,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
    initial_coupling: np.ndarray | None = None,
) -> ConnectivityComparison:
    """
    Compare two foreground contrast-connectivity representations.

    contrast_ceiling:
        One shared value strictly above admissible finite contrast.
        Represents disconnected pairs. Never choose it per sprite.

    max_iterations / tolerance:
        Numerical solver controls, not learned stylistic parameters.

    initial_coupling:
        Optional feasible starting correspondence. The default assumes
        independence. Different starts can produce different local solutions.
    """
    if not np.isfinite(contrast_ceiling) or contrast_ceiling <= 0:
        raise ValueError("contrast_ceiling must be finite and positive.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")

    prepared_source = _prepare(source, contrast_ceiling)
    prepared_target = _prepare(target, contrast_ceiling)

    return _compare_prepared(
        prepared_source,
        prepared_target,
        contrast_ceiling,
        max_iterations=max_iterations,
        tolerance=tolerance,
        initial_coupling=initial_coupling,
    )


def compare_reference_set(
    query: a1.FiltrationResult,
    references: Sequence[a1.FiltrationResult],
    *,
    contrast_ceiling: float,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> ReferenceComparison:
    """
    Reference-conditioned energy:
        mean pairwise connectivity distance.

    Lower means closer under this representation, not more aesthetically
    correct and not a calibrated probability.
    """
    references = list(references)
    if not references:
        raise ValueError("Reference set cannot be empty.")

    comparisons = [
        compare_connectivity(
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
