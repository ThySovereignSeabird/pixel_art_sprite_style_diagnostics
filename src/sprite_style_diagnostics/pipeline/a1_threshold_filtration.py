"""
(1) Threshold filtration

Construct a graph with nodes as pixels
and weighted edges as the lchmetric distance between neighboring pixels. 

Then, given a threshold t, foreground adjacency edges that are at most t
belong to the same connected component.

Whether any pair of pixels in the sprite have a path connecting them
(i.e., are part of the same connected component)
can be expressed as a function over t.

-----

Bottleneck connection value between any pair of pixels p, q in the sprite
= the lowest contrast threshold t at which p and q are connected.
Computed conceptually under side adjacency (b4) and side-and-corner adjacency (b8).

The difference in t's (b4(p, q) - b8(p, q))
indicates to what extent admitting diagonal contact changes connectivity between p and q.

-----

Lightness progression helps distinguish a gradient like

0.20 → 0.25 → 0.30 → 0.35 → 0.40 (gradation)

from a gradient like

0.20 → 0.25 → 0.20 → 0.25 → 0.20 (dithering or noise)

================================
"""
from dataclasses import dataclass
from collections.abc import Callable, Sequence
import numpy as np
from helmlab import Helmlab

from sprite_style_diagnostics.pipeline import a0_input as a0

hl = Helmlab()
EdgeWeightFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]

l_contrast_function: EdgeWeightFunc = (  # unsigned l
    lambda src, dst: np.abs(dst[..., 0] - src[..., 0]).astype(np.float32)
)
ab_contrast_function: EdgeWeightFunc = (  # unsigned ab-chromaticity
    lambda src, dst: np.hypot(dst[..., 1] - src[..., 1], dst[..., 2] - src[..., 2]).astype(np.float32)
)
coupled_contrast_function: EdgeWeightFunc = (  # unsigned distance
    lambda src, dst: hl.metric.distance(src, dst).astype(np.float32)
)
OFFSET_SIDES = [(0, 1), (1, 0)]
OFFSET_CORNERS = [(1, 1), (1, -1)]


@dataclass(slots=True)
class ChannelBottlenecks:
    """4- and 8-connectivity bottleneck matrices for one contrast channel."""
    b4: np.ndarray  # (N, N) float32
    b8: np.ndarray  # (N, N) float32
    diagonal_gain: np.ndarray  # (N, N) float32

@dataclass(slots=True)
class LightnessProgression:
    """Path variation and unavoidable reversal under each adjacency rule."""
    v4: np.ndarray  # minimum sum of absolute lightness shifts (N, N)
    v8: np.ndarray
    r4: np.ndarray  # minimum reversal cost (N, N)
    r8: np.ndarray

@dataclass(slots=True)
class SpriteFiltration:
    """Results of threshold filtration for a single sprite."""
    fg_coords: np.ndarray  # (N, 2) int array of (row, col) foreground coords
    fg_labgen: np.ndarray  # (N, 3) float array of foreground labgen colors
    fg_labmetric: np.ndarray  # (N, 3) float array of foreground labmetric colors

    channels: dict[str, ChannelBottlenecks]  # "lightness", "chromatic", "coupled"
    lightness_difference: np.ndarray  # (N, N): L[p] - L[q]
    progression: LightnessProgression


def threshold_filtration(sprites: a0.SpriteBatch) -> list[SpriteFiltration]:
    """Computes multi-channel threshold filtration for every sprite in the batch."""
    labgens = sprites.labgen
    labmetrics = sprites.labmetric

    return [
        _compute_single_filtration(labgens[i], labmetrics[i], sprites.opaque_mask[i])
        for i in range(sprites.batch_size)
    ]

def _compute_single_filtration(
        labgen: np.ndarray,
        labmetric: np.ndarray,
        mask: np.ndarray
        ) -> SpriteFiltration:
    """
    Compute 4- and 8-connected bottleneck matrices across three channels and lightness progression.
    """
    fg_coords = np.argwhere(mask)
    fg_labgen = labgen[mask]
    fg_labmetric = labmetric[mask]
    n_nodes = len(fg_coords)

    node_ids = np.full(mask.shape, -1, dtype=np.int32)
    node_ids[mask] = np.arange(n_nodes, dtype=np.int32)

    lightness = fg_labgen[:, 0].astype(np.float64)
    lightness_difference = (lightness[:, None] - lightness[None, :])

    channels = {}
    progression = None

    configured_channels = (
        ("lightness", l_contrast_function, labgen),
        ("chromatic", ab_contrast_function, labgen),
        ("coupled", coupled_contrast_function, labmetric),
    )
    for name, func, lab in configured_channels:
        # get side edges and corner edges
        u4, v4, w4 = _build_grid_edges(
            lab, mask, node_ids, OFFSET_SIDES, func
        )
        ux, vx, wx = _build_grid_edges(
            lab, mask, node_ids, OFFSET_CORNERS, func
        )

        u8, v8, w8 = _finalize_edges(u4 + ux, v4 + vx, w4 + wx)
        u4, v4, w4 = _finalize_edges(u4, v4, w4)

        for weights in (w4, w8):
            if not np.isfinite(weights).all():
                raise ValueError(f"{name}: non-finite edge weights.")
            if np.any(weights < 0):
                raise ValueError(f"{name}: bottleneck edge weights must be nonnegative.")

        # bottleneck matrices
        b4 = _bottleneck_matrix(u4, v4, w4, n_nodes)
        b8 = _bottleneck_matrix(u8, v8, w8, n_nodes)

        channels[name] = ChannelBottlenecks(
            b4=b4, b8=b8, diagonal_gain=_compute_diagonal_gain(b4, b8)
        )

        # cache for lightness progression
        if name == "lightness":
            progression = _lightness_progression(
                u4, v4, w4, u8, v8, w8, lightness
            )

    assert progression is not None

    return SpriteFiltration(
        fg_coords=fg_coords,
        fg_labgen=fg_labgen,
        fg_labmetric=fg_labmetric,
        channels=channels,
        lightness_difference=lightness_difference,
        progression=progression
    )

def _build_grid_edges(
    lab: np.ndarray,
    mask: np.ndarray,
    node_ids: np.ndarray,
    offsets: Sequence[tuple[int, int]],
    weight_func: EdgeWeightFunc,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build undirected weighted edges between foreground pixels along offsets."""
    height, width = mask.shape
    u_list, v_list, w_list = [], [], []

    for dr, dc in offsets:
        # bounding box of source
        r0_src, r1_src = max(0, -dr), min(height, height - dr)
        c0_src, c1_src = max(0, -dc), min(width, width - dc)

        # bounding box of destination
        r0_dst, r1_dst = r0_src + dr, r1_src + dr
        c0_dst, c1_dst = c0_src + dc, c1_src + dc

        # intersect source mask and destination mask
        valid = mask[r0_src:r1_src, c0_src:c1_src] & mask[r0_dst:r1_dst, c0_dst:c1_dst]
        if not np.any(valid):
            continue

        # get colors
        src_colors = lab[r0_src:r1_src, c0_src:c1_src][valid]
        dst_colors = lab[r0_dst:r1_dst, c0_dst:c1_dst][valid]

        u_list.append(node_ids[r0_src:r1_src, c0_src:c1_src][valid])
        v_list.append(node_ids[r0_dst:r1_dst, c0_dst:c1_dst][valid])
        w_list.append(weight_func(src_colors, dst_colors))

    return u_list, v_list, w_list

def _finalize_edges(
        u: list[np.ndarray],
        v: list[np.ndarray],
        w: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.concatenate(u), np.concatenate(v), np.concatenate(w, dtype=np.float32)) if u else (    # pylint: disable=unexpected-keyword-arg
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    )

def _bottleneck_matrix(u: np.ndarray, v: np.ndarray, w: np.ndarray, n_nodes: int) -> np.ndarray:
    """Compute exact all-pairs bottleneck path distances via Kruskal merges."""
    bottleneck = np.full((n_nodes, n_nodes), np.inf, dtype=np.float32)
    np.fill_diagonal(bottleneck, 0.0)

    if len(w) == 0:
        return bottleneck

    order = np.argsort(w)
    u_sorted, v_sorted, w_sorted = u[order], v[order], w[order]

    parent = np.arange(n_nodes)
    members = [[i] for i in range(n_nodes)]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for ui, vi, wi in zip(u_sorted, v_sorted, w_sorted):
        ru, rv = find(int(ui)), find(int(vi))
        if ru == rv:
            continue

        if len(members[ru]) < len(members[rv]):
            ru, rv = rv, ru

        mu, mv = members[ru], members[rv]
        bottleneck[np.ix_(mu, mv)] = wi
        bottleneck[np.ix_(mv, mu)] = wi

        parent[rv] = ru
        mu.extend(mv)
        members[rv] = []

    return bottleneck

def _compute_diagonal_gain(b4: np.ndarray, b8: np.ndarray) -> np.ndarray:
    """Difference b4 - b8, 0.0 if a pair is disconnected under both topologies."""
    gain = np.zeros_like(b4, dtype=np.float32)
    both_inf = np.isinf(b4) & np.isinf(b8)
    np.subtract(b4, b8, out=gain, where=~both_inf)
    return gain

def _lightness_progression(
    u4: np.ndarray,
    v4: np.ndarray,
    w4: np.ndarray,
    u8: np.ndarray,
    v8: np.ndarray,
    w8: np.ndarray,
    lightness: np.ndarray,
) -> LightnessProgression:
    """
    R(p,q) = [V(p,q) - |L[p] - L[q]|] / 2.

    Edge weights are absolute differences of the same endpoint lightness coordinate.
    """
    lightness = np.asarray(lightness, dtype=np.float64)
    n_nodes = len(lightness)

    for u, v, w in ((u4, v4, w4), (u8, v8, w8)):
        expected = np.abs(lightness[u] - lightness[v])
        if not np.allclose(w, expected, atol=1e-7, rtol=1e-6):
            raise ValueError(
                "Progression requires lightness edge weights "
                "equal to |L[u] - L[v]|."
            )

    variation4 = _minimum_path_variation(u4, v4, w4, n_nodes)
    variation8 = _minimum_path_variation(u8, v8, w8, n_nodes)

    endpoint_magnitude = np.abs(lightness[:, None] - lightness[None, :])

    def reversal(variation):
        result = (variation - endpoint_magnitude) / 2.0

        finite = np.isfinite(result)
        if np.any(result[finite] < -1e-6):
            raise RuntimeError("Negative reversal beyond numerical roundoff.")

        result[finite] = np.maximum(result[finite], 0.0)
        return result

    return LightnessProgression(
        v4=variation4,
        v8=variation8,
        r4=reversal(variation4),
        r8=reversal(variation8),
    )

def _minimum_path_variation(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    """
    All-pairs shortest paths with nonnegative additive edge costs.

    Unlike bottlenecks, path cost is SUM of edge weights.
    Disconnected pairs remain +inf.
    Zero-cost edges are retained.
    """
    distances = np.full(
        (n_nodes, n_nodes), np.inf, dtype=np.float64
    )
    np.fill_diagonal(distances, 0.0)

    # Retain the smallest cost if duplicate edges exist.
    np.minimum.at(distances, (u, v), w)
    np.minimum.at(distances, (v, u), w)

    for k in range(n_nodes):
        through_k = (
            distances[:, k, None] + distances[None, k, :]
        )
        np.minimum(distances, through_k, out=distances)

    return distances
