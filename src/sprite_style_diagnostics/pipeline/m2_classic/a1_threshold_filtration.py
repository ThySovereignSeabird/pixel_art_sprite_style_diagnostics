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

This filtration captures connected low-contrast variation, not directional coherence.
Suppose we can use a component's standard deviation (in color space) to distinguish a gradient like

0.20 → 0.25 → 0.30 → 0.35 → 0.40 (gradation)

from a gradient like

0.20 → 0.25 → 0.20 → 0.25 → 0.20 (dithering or noise)?

================================
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from helmlab import Helmlab

from sprite_style_diagnostics.pipeline import a0_input as a0

hl = Helmlab()


@dataclass(slots=True)
class FiltrationResult:
    """Results of threshold filtration for a single sprite."""
    b4: np.ndarray              # (N, N) float32 bottleneck matrix (4-connectivity)
    b8: np.ndarray              # (N, N) float32 bottleneck matrix (8-connectivity)
    diagonal_gain: np.ndarray   # (N, N) float32: b4 - b8
    fg_coords: np.ndarray       # (N, 2) int array of (row, col) foreground indices
    fg_colors: np.ndarray       # (N, 3) float array of foreground labmetric colors

    def connected_at(self, t: float, eight_connectivity: bool) -> np.ndarray:
        """Bool adjacency matrix (N, N) indicating if p, q are connected at threshold t."""
        mat = self.b8 if eight_connectivity else self.b4
        return mat <= t

    def component_stats(self, t: float, eight_connectivity: bool = False) -> dict[str, np.ndarray]:
        """
        At threshold t, partitions foreground pixels into connected components and computes
        each component's size and color-space standard deviation.
        """
        adj = self.connected_at(t, eight_connectivity=eight_connectivity)
        n_comp, labels = connected_components(csr_matrix(adj), directed=False)

        sizes = np.bincount(labels)
        sds = np.zeros(n_comp, dtype=np.float32)

        for cid in range(n_comp):
            pts = self.fg_colors[labels == cid]
            if len(pts) > 1:
                # total standard deviation across the 3 perceptual channels (trace of covariance)
                sds[cid] = np.sqrt(np.sum(np.var(pts, axis=0)))
            else:
                sds[cid] = 0.0

        return {
            "n_components": n_comp,
            "labels": labels,  # (N,) component ID per foreground pixel
            "sizes": sizes,  # (n_comp,) pixel count per component
            "color_sds": sds,  # (n_comp,) perceptual spread
        }


def threshold_filtration(sprites: a0.SpriteBatch) -> list[FiltrationResult]:
    """Computes (1) Threshold Filtration for every sprite in the batch."""
    labs = sprites.labmetric
    results = []

    for idx in range(sprites.batch_size):
        mask = sprites.opaque_mask[idx]
        lab = labs[idx]
        results.append(_compute_single_filtration(lab, mask))

    return results


def _build_grid_edges(
    lab: np.ndarray,
    mask: np.ndarray,
    offsets: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Builds undirected weighted edges between foreground pixels for given neighbor offsets."""
    H, W = mask.shape
    node_ids = np.full((H, W), -1, dtype=np.int32)
    fg_coords = np.argwhere(mask)
    n_nodes = len(fg_coords)
    node_ids[mask] = np.arange(n_nodes)

    u_list, v_list, w_list = [], [], []

    for dr, dc in offsets:
        # valid overlapping slices
        r0_src, r1_src = max(0, -dr), min(H, H - dr)
        c0_src, c1_src = max(0, -dc), min(W, W - dc)

        r0_dst, r1_dst = r0_src + dr, r1_src + dr
        c0_dst, c1_dst = c0_src + dc, c1_src + dc

        valid = mask[r0_src:r1_src, c0_src:c1_src] & mask[r0_dst:r1_dst, c0_dst:c1_dst]
        if not np.any(valid):
            continue

        u = node_ids[r0_src:r1_src, c0_src:c1_src][valid]
        v = node_ids[r0_dst:r1_dst, c0_dst:c1_dst][valid]

        # color distance
        #diff = lab[r0_src:r1_src, c0_src:c1_src][valid] - lab[r0_dst:r1_dst, c0_dst:c1_dst][valid]
        #w = np.linalg.norm(diff, axis=-1)
        w = hl.metric.distance(
            lab[r0_src:r1_src, c0_src:c1_src][valid],
            lab[r0_dst:r1_dst, c0_dst:c1_dst][valid]
        )

        u_list.append(u)
        v_list.append(v)
        w_list.append(w)

    if not u_list:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            n_nodes
        )

    return (
        np.concatenate(u_list),
        np.concatenate(v_list),
        np.concatenate(w_list).astype(np.float32),
        n_nodes,
    )


def _bottleneck_matrix(u: np.ndarray, v: np.ndarray, w: np.ndarray, n_nodes: int) -> np.ndarray:
    """
    Computes exact all-pairs minimax (bottleneck) path distance via Kruskal's algorithm.
    Disconnected foreground islands have bottleneck distance np.inf.
    """
    B = np.full((n_nodes, n_nodes), np.inf, dtype=np.float32)
    np.fill_diagonal(B, 0.0)

    if len(w) == 0:
        return B

    order = np.argsort(w)
    u_sorted, v_sorted, w_sorted = u[order], v[order], w[order]

    # maintain component member lists for direct Cartesian updates upon MST merge
    parent = np.arange(n_nodes)
    members = [[i] for i in range(n_nodes)]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ui, vi, wi in zip(u_sorted, v_sorted, w_sorted):
        ru, rv = find(int(ui)), find(int(vi))
        if ru != rv:
            # merge smaller list into larger list
            if len(members[ru]) < len(members[rv]):
                ru, rv = rv, ru

            mu, mv = members[ru], members[rv]
            # every pair crossing (mu, mv) is connected for the first time at threshold wi
            ix = np.ix_(mu, mv)
            B[ix] = wi
            B[np.ix_(mv, mu)] = wi

            parent[rv] = ru
            mu.extend(mv)
            members[rv] = []

    return B


def _compute_single_filtration(lab: np.ndarray, mask: np.ndarray) -> FiltrationResult:
    # half-neighborhood offsets avoid duplicate undirected edges
    offsets_4 = [(0, 1), (1, 0)]
    offsets_8 = [(0, 1), (1, 0), (1, 1), (1, -1)]

    u4, v4, w4, n_nodes = _build_grid_edges(lab, mask, offsets_4)
    u8, v8, w8, _ = _build_grid_edges(lab, mask, offsets_8)

    b4 = _bottleneck_matrix(u4, v4, w4, n_nodes)
    b8 = _bottleneck_matrix(u8, v8, w8, n_nodes)

    # handle np.inf - np.inf -> 0.0 for disconnected islands under both topologies
    #diag_gain = np.where(np.isinf(b4) & np.isinf(b8), 0.0, b4 - b8).astype(np.float32)

    diag_gain = np.zeros_like(b4)
    not_both_disconnected = ~(np.isinf(b4) & np.isinf(b8))
    np.subtract(
        b4,
        b8,
        out=diag_gain,
        where=not_both_disconnected,
    )

    return FiltrationResult(
        b4=b4,
        b8=b8,
        diagonal_gain=diag_gain,
        fg_coords=np.argwhere(mask),
        fg_colors=lab[mask],
    )
