"""
(2) Contrast-connectivity comparison

channels:
    "coupled"    -> b4, b8
    "lightness"  -> b4, b8
    "chromatic"  -> b4, b8
    "progression" -> r4, r8, lightness_difference

connectivity objective:
    0.5 * loss(b4) + 0.5 * loss(b8)

progression objective:
    (1 - endpoint_weight) * [loss(r4) + loss(r8)] / 2
    + endpoint_weight * loss(signed_lightness)

every relation loss is:
    sum P[i,r] P[j,s] (X[i,j] - Y[r,s])**2

disjoint pairs are represented by an explicit finite ceiling.

================================
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import ot

from sprite_style_diagnostics.pipeline import a1_threshold_filtration as a1

Channel = Literal["lightness", "chromatic", "coupled", "progression"]


@dataclass(slots=True)
class ConnectivityComparison:
    """Comparison of two sprites on one channel under a shared correspondence."""
    channel: Channel
    distance: float
    relation_losses: dict[str, float]
    relation_weights: dict[str, float]

    coupling: np.ndarray  # (N_X, N_Y); total mass = 1
    source_mass: np.ndarray  # (N_X,)
    target_mass: np.ndarray  # (N_Y,)

    source_coords: np.ndarray
    target_coords: np.ndarray

    loss_history: np.ndarray
    iterations: int
    converged: bool
    final_gap: float

    contrast_ceiling: float
    numerical_scale: float

    @property
    def source_to_target(self) -> np.ndarray:
        """Conditional target distribution for each source pixel (each row sums to 1)."""
        return self.coupling / self.source_mass[:, None]

    @property
    def loss4(self) -> float:
        """b4 or r4, depending on channel."""
        name = "r4" if self.channel == "progression" else "b4"
        return self.relation_losses[name]

    @property
    def loss8(self) -> float:
        """b8 or r8, depending on channel."""
        name = "r8" if self.channel == "progression" else "b8"
        return self.relation_losses[name]


def compare_connectivity(
    source: a1.SpriteFiltration,
    target: a1.SpriteFiltration,
    *,
    channel: Channel,
    contrast_ceiling: float = 1.5,
    endpoint_weight: float = 0.5,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
    initial_coupling: np.ndarray | None = None,
) -> ConnectivityComparison:
    """
    Compare two foreground contrast-connectivity representations.

    contrast_ceiling:
        Shared finite replacement for disconnected pairs in this channel.
        For progression, it applies to r4/r8. Should be constant for model's runtime.

    endpoint_weight:
        Only relevant to progression.
        Default: half the objective for reversal, half for endpoints.

    initial_coupling:
        Optional feasible GW correspondence. Default = independent src/target masses.
    """
    if channel not in ("coupled", "lightness", "chromatic", "progression"):
        raise ValueError(f"Unknown channel: {channel}")

    if not np.isfinite(contrast_ceiling) or contrast_ceiling <= 0:
        raise ValueError("contrast_ceiling must be finite and positive.")
    if not np.isfinite(endpoint_weight) or not 0 <= endpoint_weight <= 1:
        raise ValueError("endpoint_weight must be between zero and one.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")

    prepared_source = _prepare(source, channel, contrast_ceiling, endpoint_weight)
    prepared_target = _prepare(target, channel, contrast_ceiling, endpoint_weight)

    return _compare_prepared(
        prepared_source,
        prepared_target,
        channel=channel,
        contrast_ceiling=contrast_ceiling,
        max_iterations=max_iterations,
        tolerance=tolerance,
        initial_coupling=initial_coupling,
    )


@dataclass(slots=True)
class _PreparedChannel:
    matrices: tuple[np.ndarray, ...]
    names: tuple[str, ...]
    weights: np.ndarray
    mass: np.ndarray
    coords: np.ndarray

def _prepare(
    result: a1.SpriteFiltration,
    channel: Channel,
    contrast_ceiling: float,
    endpoint_weight: float,
) -> _PreparedChannel:
    coords = np.asarray(result.fg_coords)
    n = len(coords)

    if n == 0:
        raise ValueError("Cannot compare an empty foreground.")
    if coords.shape != (n, 2):
        raise ValueError("fg_coords must have shape (N, 2).")

    if channel == "progression":
        matrices = [
            result.progression.r4,
            result.progression.r8,
            result.lightness_difference,
        ]
        names = ("r4", "r8", "lightness_difference")
        weights = np.array([
            (1.0 - endpoint_weight) / 2.0,
            (1.0 - endpoint_weight) / 2.0,
            endpoint_weight,
        ])
    else:
        bottlenecks = result.channels[channel]
        matrices = [bottlenecks.b4, bottlenecks.b8]
        names = ("b4", "b8")
        weights = np.array([0.5, 0.5])

    prepared = []

    for name, raw in zip(names, matrices):
        matrix = np.asarray(raw, dtype=np.float64)

        if matrix.shape != (n, n):
            raise ValueError(f"{channel}.{name}: incorrect shape.")

        if name == "lightness_difference":
            if not np.isfinite(matrix).all():
                raise ValueError("Signed endpoints must be finite.")
            if not np.allclose(matrix, -matrix.T, atol=1e-8):
                raise ValueError("Signed endpoints must be antisymmetric.")
            if not np.allclose(np.diag(matrix), 0.0, atol=1e-8):
                raise ValueError("Signed endpoint diagonal must be zero.")

            prepared.append(matrix.copy())
            continue

        if np.isnan(matrix).any() or np.isneginf(matrix).any():
            raise ValueError(f"{channel}.{name}: invalid values.")
        if np.any(matrix < 0):
            raise ValueError(f"{channel}.{name}: negative values.")
        if not np.allclose(matrix, matrix.T, atol=1e-8, rtol=1e-6):
            raise ValueError(f"{channel}.{name}: must be symmetric.")
        if not np.allclose(np.diag(matrix), 0.0, atol=1e-8):
            raise ValueError(f"{channel}.{name}: diagonal must be zero.")

        finite = matrix[np.isfinite(matrix)]
        if finite.size and finite.max() >= contrast_ceiling:
            raise ValueError(
                f"{channel}.{name}: contrast_ceiling must exceed "
                "all finite values."
            )

        capped = matrix.copy()
        capped[np.isposinf(capped)] = contrast_ceiling
        prepared.append(capped)

    if np.any(prepared[1] > prepared[0] + 1e-7):
        raise ValueError(
            f"{channel}: expected 8-connectivity values <= 4-connectivity values."
        )

    return _PreparedChannel(
        matrices=tuple(prepared),
        names=names,
        weights=weights,
        mass=np.full(n, 1.0 / n, dtype=np.float64),
        coords=coords.copy(),
    )


def _compare_prepared(
    source: _PreparedChannel,
    target: _PreparedChannel,
    *,
    channel: Channel,
    contrast_ceiling: float,
    max_iterations: int,
    tolerance: float,
    initial_coupling: np.ndarray | None,
) -> ConnectivityComparison:
    a, b = source.mass, target.mass

    coupling = (
        np.outer(a, b) if initial_coupling is None else
        _validate_initial_coupling(initial_coupling, a, b)
    )

    objective = _Objective(source, target)
    history = [objective.value(coupling)]
    iterations = 0

    numerical_scale = max(
        float(np.max(np.abs(matrix)))
        for matrix in (*source.matrices, *target.matrices)
    )
    numerical_scale = max(numerical_scale, 1e-12)

    gap_tolerance = tolerance * contrast_ceiling**2

    for _ in range(max_iterations):
        gradient = objective.gradient(coupling)

        # Frank-Wolfe linear subproblem: minimize <gradient, Q> over feasible transport couplings
        proposal = ot.emd(a, b, gradient, numItermax=100000)
        direction = proposal - coupling

        linear = float(np.sum(gradient * direction))
        gap = max(0.0, -linear)

        if gap <= gap_tolerance:
            break

        quadratic = objective.quadratic_coefficient(direction)

        candidates = [0.0, 1.0]
        if quadratic > 0:
            candidates.append(float(np.clip(-linear / (2.0 * quadratic), 0.0, 1.0)))

        changes = [linear * step + quadratic * step**2 for step in candidates]
        step = candidates[int(np.argmin(changes))]

        if step == 0.0:
            break

        coupling = coupling + step * direction
        history.append(objective.value(coupling))
        iterations += 1

    gradient = objective.gradient(coupling)
    proposal = ot.emd(a, b, gradient, numItermax=100000)
    final_gap = max(
        0.0,
        float(np.sum(gradient * (coupling - proposal))),
    )

    # squared losses are nonnegative, clamp roundoff only
    losses = objective.relation_losses(coupling)

    if np.min(losses) < -1e-8 * contrast_ceiling**2:
        raise RuntimeError("Unexpected negative GW loss.")

    losses = np.maximum(losses, 0.0)

    return ConnectivityComparison(
        channel=channel,
        distance=float(source.weights @ losses),
        relation_losses=dict(zip(source.names, map(float, losses))),
        relation_weights=dict(zip(source.names, map(float, source.weights))),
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
        numerical_scale=numerical_scale,
    )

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
    if not np.allclose(coupling.sum(axis=1), source_mass, atol=1e-8):
        raise ValueError("initial_coupling has incorrect source marginals.")
    if not np.allclose(coupling.sum(axis=0), target_mass, atol=1e-8):
        raise ValueError("initial_coupling has incorrect target marginals.")

    return coupling

class _Objective:
    """General squared relational objective."""

    def __init__(self, source: _PreparedChannel, target: _PreparedChannel):
        if source.names != target.names:
            raise ValueError("Source and target relation names differ.")
        if not np.allclose(source.weights, target.weights):
            raise ValueError("Source and target relation weights differ.")

        self.pairs = list(zip(source.matrices, target.matrices))
        self.weights = source.weights

        self.row_constants = []
        self.column_constants = []

        a, b = source.mass, target.mass

        for cx, cy in self.pairs:
            sx, sy = cx * cx, cy * cy

            self.row_constants.append((sx @ a)[:, None] + (sy @ b)[None, :])
            self.column_constants.append((sx.T @ a)[:, None] + (sy.T @ b)[None, :])

    def relation_losses(self, coupling: np.ndarray) -> np.ndarray:
        losses = []

        for (cx, cy), const in zip(self.pairs, self.row_constants):
            cross = cx @ coupling @ cy.T
            losses.append(
                np.sum((const - 2.0 * cross) * coupling)
            )

        return np.asarray(losses)

    def value(self, coupling: np.ndarray) -> float:
        return float(self.weights @ self.relation_losses(coupling))

    def gradient(self, coupling: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(coupling)

        for weight, (cx, cy), row_const, col_const in zip(
            self.weights,
            self.pairs,
            self.row_constants,
            self.column_constants,
        ):
            gradient += weight * (
                row_const
                + col_const
                - 2.0 * (
                    cx @ coupling @ cy.T
                    + cx.T @ coupling @ cy
                )
            )

        return gradient

    def quadratic_coefficient(self, direction: np.ndarray) -> float:
        coefficients = [
            -2.0 * np.sum(direction * (cx @ direction @ cy.T))
            for cx, cy in self.pairs
        ]

        return float(self.weights @ np.asarray(coefficients))
