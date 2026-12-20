"""
(1) KNN

================================
"""
from collections.abc import Sequence

import numpy as np

from sprite_style_diagnostics.pipeline import (
    a2_contrast_connectivity as a2,
)

CHANNELS = ["lightness", "chromatic", "coupled", "progression"]


def flatten_rgba(images: Sequence[np.ndarray]) -> np.ndarray:
    """Flatten RGBA sprites into vectors in [0, 1]."""
    arrays = []

    for image in images:
        rgba = np.asarray(image)

        if rgba.ndim != 3 or rgba.shape[-1] != 4:
            raise ValueError("Expected an H x W x 4 RGBA image.")
        if rgba.dtype != np.uint8:
            raise ValueError("Expected uint8 RGBA values.")

        rgba = rgba.astype(np.float64) / 255.0
        rgba[rgba[..., 3] == 0, :3] = 0.0
        arrays.append(rgba.ravel())

    if not arrays:
        raise ValueError("No images supplied.")

    return np.stack(arrays)


def pixel_distances(query_vectors: np.ndarray, reference_vectors: np.ndarray) -> np.ndarray:
    """Mean squared pixel difference; output shape (queries, references)."""
    query = np.asarray(query_vectors, dtype=np.float64)
    reference = np.asarray(reference_vectors, dtype=np.float64)

    if (
        query.ndim != 2
        or reference.ndim != 2
        or query.shape[1] != reference.shape[1]
    ):
        raise ValueError("Expected matching vector dimensions.")

    squared = (
        np.sum(query**2, axis=1)[:, None]
        + np.sum(reference**2, axis=1)[None, :]
        - 2.0 * query @ reference.T
    )

    return np.maximum(squared, 0.0) / query.shape[1]



def channel_bottleneck_table(queries, references, n_quantiles=128):
    """
    Precompute bottleneck differences.

    Returns:
        distances: (queries, references)

    Each channel independently optimizes its correspondence.
    Reweighting this table does not require rerunning GW.
    """
    queries = list(queries)
    references = list(references)

    if not queries or not references:
        raise ValueError("Queries and references must be nonempty.")
    if not isinstance(n_quantiles, int) or n_quantiles < 1:
        raise ValueError("n_quantiles must be a positive integer.")

    # Midpoints approximate the Wasserstein quantile integral.
    probabilities = (
        np.arange(n_quantiles, dtype=np.float64) + 0.5
    ) / n_quantiles

    def represent(sprite):
        bottlenecks = sprite.channels["coupled"]
        vectors = []

        for topology in ("b4", "b8"):
            matrix = np.asarray(
                getattr(bottlenecks, topology),
                dtype=np.float64,
            )

            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"{topology}: expected a square matrix.")
            if np.isnan(matrix).any() or np.any(matrix < 0):
                raise ValueError(f"{topology}: invalid bottleneck values.")

            # Upper triangle: exclude self-pairs and duplicate pairs.
            rows, cols = np.triu_indices(len(matrix), k=1)
            values = matrix[rows, cols]
            values = values[np.isfinite(values)]

            if values.size == 0:
                raise ValueError(
                    f"{topology}: no finite distinct-pixel pairs. "
                    "This sprite needs an explicit missing-topology policy; "
                    "do not represent missing connectivity as zeros."
                )

            vectors.append(
                np.quantile(values, probabilities)
            )

        return np.concatenate(vectors)

    # Compute each representation once, not once per sprite pair.
    query_vectors = np.stack([
        represent(sprite) for sprite in queries
    ])
    reference_vectors = np.stack([
        represent(sprite) for sprite in references
    ])

    # Batched squared Euclidean distances.
    squared = (
        np.sum(query_vectors**2, axis=1)[:, None]
        + np.sum(reference_vectors**2, axis=1)[None, :]
        - 2.0 * query_vectors @ reference_vectors.T
    )

    # Concatenation has 2 * n_quantiles entries:
    # this averages quantile error and gives b4/b8 equal weight.
    distances = np.maximum(squared, 0.0) / (2 * n_quantiles)

    return distances


def channel_distance_table(
    queries,
    references,
    channels,
    *,
    ceilings: dict[str, float],
    endpoint_weight: float = 0.5,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
):
    """
    Precompute expensive channel comparisons.

    Returns:
        distances: (queries, references, 4)
        converged: (queries, references, 4)

    Each channel independently optimizes its correspondence.
    Reweighting this table does not require rerunning GW.
    """
    queries = list(queries)
    references = list(references)

    if not queries or not references:
        raise ValueError("Queries and references must be nonempty.")

    distances = np.empty((len(queries), len(references), len(channels)), dtype=np.float64)
    converged = np.empty(distances.shape, dtype=bool)

    for i, query in enumerate(queries):
        for j, reference in enumerate(references):
            for c, channel in enumerate(channels):
                result = a2.compare_connectivity(
                    query,
                    reference,
                    channel=channel,
                    contrast_ceiling=ceilings[channel],
                    endpoint_weight=endpoint_weight,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                )

                distances[i, j, c] = result.distance
                converged[i, j, c] = result.converged

    return distances, converged


def channel_scales(training_pair_distances: np.ndarray, channels = CHANNELS) -> np.ndarray:
    """
    Median positive distance per channel, from TRAINING pairs only.

    Input shape: (..., 4).
    Use distinct-sprite pairs; exclude self-comparisons.

    This fixes channel units without normalizing individual sprites.
    """
    values = np.asarray(training_pair_distances, dtype=np.float64)

    if values.shape[-1] != len(channels):
        raise ValueError("Expected four channel distances.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Distances must be finite and nonnegative.")

    values = values.reshape(-1, len(channels))
    scales = []

    for c, channel in enumerate(channels):
        positive = values[:, c][values[:, c] > 0]

        if not len(positive):
            raise ValueError(
                f"No positive training distances for {channel}; "
                "check that channel before assigning a scale."
            )

        scales.append(np.median(positive))

    return np.asarray(scales)


def combine_channels(
    distances: np.ndarray,
    *,
    channels = CHANNELS,
    weights: dict[str, float],
    scales: np.ndarray | None = None,
) -> np.ndarray:
    """
    Weighted mean of fixed-scale channel distances.

    Zero weight disables a channel.
    Output shape: distances.shape[:-1].
    """
    distances = np.asarray(distances, dtype=np.float64)

    if distances.shape[-1] != len(channels):
        raise ValueError("Expected four channel distances.")
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Distances must be finite and nonnegative.")

    unknown = set(weights) - set(channels)
    if unknown:
        raise ValueError(f"Unknown channels: {unknown}")

    w = np.array([weights.get(c, 0.0) for c in channels])
    if (
        not np.isfinite(w).all()
        or np.any(w < 0)
        or w.sum() <= 0
    ):
        raise ValueError("Weights must be nonnegative with positive sum.")

    if scales is None:
        scales = np.ones(len(channels))

    scales = np.asarray(scales, dtype=np.float64)
    if (
        scales.shape != (len(channels),)
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("Expected four positive finite scales.")

    return (distances / scales) @ (w / w.sum())


def knn_predict(
    distances: np.ndarray,
    reference_labels: Sequence[str],
    *,
    k: int = 3,
):
    """
    Uniform-vote KNN from a precomputed distance matrix.

    Ties:
      1. More votes.
      2. Smaller summed neighbor distance.
      3. Label string, for deterministic final tie-breaking.
    """
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(reference_labels, dtype=str)

    if distances.ndim != 2 or distances.shape[1] != len(labels):
        raise ValueError("Distance columns must match reference labels.")
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Distances must be finite and nonnegative.")
    if not 1 <= k <= len(labels):
        raise ValueError("k must be between 1 and reference count.")

    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]

    predictions = []
    votes = []

    for row, indices in zip(distances, neighbors):
        neighbor_labels = labels[indices]
        counts = {
            label: int(np.sum(neighbor_labels == label))
            for label in np.unique(neighbor_labels)
        }

        winner = min(
            counts,
            key=lambda label: (
                -counts[label],
                float(row[indices[neighbor_labels == label]].sum()),
                label,
            ),
        )

        predictions.append(winner)
        votes.append({
            label: count / k
            for label, count in counts.items()
        })

    return {
        "predictions": np.asarray(predictions),
        "neighbor_indices": neighbors,
        "neighbor_distances": np.take_along_axis(
            distances, neighbors, axis=1
        ),
        "vote_fractions": votes,
    }
