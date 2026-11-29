"""
(0) Native grid descriptors

Extracts four measurement families:
- local transitions
- silhouette-neighborhood relationships
- contrast connectivity organization
- absolute palette occupancy

================================
"""

from dataclasses import dataclass
import numpy as np

from sprite_style_diagnostics import utils

# GROUPS = ("transition", "boundary", "connectivity", "palette")

@dataclass
class Grid:
    srgb: np.ndarray
    mask: np.ndarray
    color: np.ndarray
    pairs: np.ndarray
    delta: np.ndarray
    magnitude: np.ndarray
    boundary: np.ndarray
    boundary_delta: np.ndarray


def make_grid(image):
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255.0
    alpha = rgba[..., 3]

    # flag partial-alpha pixels.
    if np.any((alpha > 0) & (alpha < 1)):
        raise ValueError(
            "Partial alpha encountered. Define a compositing/masking policy "
            "before using this extractor."
        )

    mask = alpha > 0
    if not mask.any():
        raise ValueError("Empty foreground.")

    h, w = mask.shape
    color = utils.srgb_to_oklab(rgba[..., :3])
    color[~mask] = 0.0

    pairs = []
    boundary = np.zeros_like(mask)

    for y, x in np.argwhere(mask):
        i = y * w + x

        # each undirected foreground edge appears once.
        for dy, dx in ((0, 1), (1, 0)):
            yy, xx = y + dy, x + dx
            if yy < h and xx < w and mask[yy, xx]:
                pairs.append((i, yy * w + xx))

        # outside the canvas counts as outside the silhouette.
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < h and 0 <= xx < w) or not mask[yy, xx]:
                boundary[y, x] = True
                break

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    flat_color = color.reshape(-1, 3)
    delta = flat_color[pairs[:, 1]] - flat_color[pairs[:, 0]]
    magnitude = np.linalg.norm(delta, axis=1)

    # boundary-to-interior comparisons, not outline detection.
    inward_delta = []
    for y, x in np.argwhere(boundary):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = y + dy, x + dx
            if (
                0 <= yy < h
                and 0 <= xx < w
                and mask[yy, xx]
                and not boundary[yy, xx]
            ):
                inward_delta.append(color[yy, xx] - color[y, x])

    inward_delta = np.asarray(inward_delta, dtype=float).reshape(-1, 3)

    return Grid(
        rgba, mask, color, pairs, delta, magnitude,
        boundary, inward_delta,
    )


def fit_thresholds(grids, count=6):
    """Fit ONE shared contrast scale using training sprites only."""
    values = [g.magnitude for g in grids if len(g.magnitude)]
    if not values:
        raise ValueError("Training sprites have no foreground adjacency edges.")

    values = np.concatenate(values)
    positive = values[values > 1e-10]
    if not len(positive):
        raise ValueError("Training sprites contain no nonzero color transitions.")

    # duplicate quantiles are harmless, but remove them to avoid redundancy.
    thresholds = np.unique(
        np.quantile(positive, np.linspace(0.10, 0.90, count))
    )
    return thresholds


def component_labels(grid, threshold):
    """Four-connected components using only edges below the threshold."""
    n = grid.mask.size
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (a, b), distance in zip(grid.pairs, grid.magnitude):
        if distance <= threshold:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

    foreground = np.flatnonzero(grid.mask.ravel())
    roots = np.array([find(i) for i in foreground])
    _, inverse = np.unique(roots, return_inverse=True)

    labels = np.full(n, -1, dtype=int)
    labels[foreground] = inverse
    return labels.reshape(grid.mask.shape)


def _quantiles(values):
    if len(values) == 0:
        return np.zeros(3)
    return np.quantile(values, [0.25, 0.50, 0.90])


def describe(grid, thresholds):
    values, names, groups = [], [], []

    def add(group, name, value):
        groups.append(group)
        names.append(f"{group}.{name}")
        values.append(float(value))

    # ---------- Local transitions ----------
    channels = {
        "abs_dL": np.abs(grid.delta[:, 0]),
        "chroma_delta": np.linalg.norm(grid.delta[:, 1:], axis=1),
        "color_delta": grid.magnitude,
    }
    for channel, data in channels.items():
        for q, value in zip(("q25", "q50", "q90"), _quantiles(data)):
            add("transition", f"{channel}.{q}", value)

    foreground_count = int(grid.mask.sum())
    for k, threshold in enumerate(thresholds):
        strong = grid.magnitude > threshold
        degree = np.zeros(grid.mask.size, dtype=int)
        if strong.any():
            np.add.at(degree, grid.pairs[strong].ravel(), 1)

        fg_degree = degree[grid.mask.ravel()]
        add(
            "transition", f"t{k}.strong_edge_fraction",
            strong.mean() if len(strong) else 0,
        )
        add(
            "transition", f"t{k}.degree_one_fraction",
            np.mean(fg_degree == 1),
        )
        add(
            "transition", f"t{k}.degree_two_plus_fraction",
            np.mean(fg_degree >= 2),
        )

    # ---------- Silhouette-neighborhood relations ----------
    bd = grid.boundary_delta
    add("boundary", "has_inward_comparisons", len(bd) > 0)

    boundary_channels = {
        # Sign is defined as interior minus boundary.
        "signed_dL": bd[:, 0],
        "abs_dL": np.abs(bd[:, 0]),
        "chroma_delta": np.linalg.norm(bd[:, 1:], axis=1),
    }
    for channel, data in boundary_channels.items():
        for q, value in zip(("q25", "q50", "q90"), _quantiles(data)):
            add("boundary", f"{channel}.{q}", value)

    # ---------- Contrast-connectivity organization ----------
    for k, threshold in enumerate(thresholds):
        labels = component_labels(grid, threshold)
        foreground_labels = labels[grid.mask]
        sizes = np.bincount(foreground_labels)
        fractions = sizes / foreground_count

        flat_labels = labels.ravel()
        crossing = (
            flat_labels[grid.pairs[:, 0]]
            != flat_labels[grid.pairs[:, 1]]
        )

        add("connectivity", f"t{k}.components_per_pixel",
            len(sizes) / foreground_count)
        add("connectivity", f"t{k}.largest_fraction", fractions.max())
        add("connectivity", f"t{k}.median_component_fraction",
            np.median(fractions))
        add("connectivity", f"t{k}.singleton_pixel_fraction",
            np.sum(sizes == 1) / foreground_count)
        add("connectivity", f"t{k}.crossing_edge_fraction",
            crossing.mean() if len(crossing) else 0)

    # ---------- Absolute palette control ----------
    # Fixed OKLab bins, shared across all sprites.
    edges = [
        np.linspace(0, 1, 5),
        np.linspace(-0.5, 0.5, 5),
        np.linspace(-0.5, 0.5, 5),
    ]
    hist, _ = np.histogramdd(grid.color[grid.mask], bins=edges)
    hist /= hist.sum()

    for index, value in enumerate(hist.ravel()):
        add("palette", f"bin_{index}", value)

    return (
        np.asarray(values),
        np.asarray(names),
        np.asarray(groups),
    )


def raw_vector(grid):
    """Return flattened-pixel baseline with transparent RGB removed."""
    rgba = grid.rgba.copy()
    rgba[..., :3] *= rgba[..., 3:4]
    return rgba.ravel()
