import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp


def fit_scaler(features, training_indices, groups):
    train = features[training_indices]
    mean = train.mean(axis=0)
    std = train.std(axis=0)

    scale = np.zeros_like(std)
    nonconstant = std > 1e-8
    scale[nonconstant] = 1.0 / std[nonconstant]

    # Give each family comparable aggregate dimensional weight.
    for group in np.unique(groups):
        mask = groups == group
        scale[mask] /= np.sqrt(mask.sum())

    return mean, scale


def transform(features, mean, scale):
    return (features - mean) * scale


def group_distances(z, candidate, references, groups, active_groups):
    """Returns [number of references, number of active families]."""
    references = np.asarray(references, dtype=int)
    difference = z[references] - z[candidate]

    return np.column_stack([
        np.sum(difference[:, groups == group] ** 2, axis=1)
        for group in active_groups
    ])


def reference_energy(distances, weights, tau=1.0):
    """NumPy inference interface. Lower energy means closer."""
    if tau <= 0:
        raise ValueError("tau must be positive.")
    if len(distances) == 0:
        raise ValueError("At least one reference is required.")

    per_reference = distances @ weights
    return float(
        -tau * (
            logsumexp(-per_reference / tau)
            - np.log(len(per_reference))
        )
    )


class GroupMetric(nn.Module):
    """
    Learns nonnegative family weights.

    Weights sum to the number of groups, fixing overall metric scale.
    Initial weights are all 1.
    """

    def __init__(self, n_groups, tau=1.0):
        super().__init__()
        if n_groups < 1:
            raise ValueError("At least one group is required.")
        if tau <= 0:
            raise ValueError("tau must be positive.")

        self.logits = nn.Parameter(torch.zeros(n_groups))
        self.n_groups = n_groups
        self.tau = float(tau)

    @property
    def weights(self):
        return self.n_groups * torch.softmax(self.logits, dim=0)

    def forward(self, distances, mask=None):
        """
        distances: [..., references, groups]
        mask:      [..., references], True for actual references

        Supports padded batches of reference sets.
        """
        per_reference = distances @ self.weights

        if mask is None:
            mask = torch.ones_like(per_reference, dtype=torch.bool)

        counts = mask.sum(dim=-1)
        if torch.any(counts == 0):
            raise ValueError("Every episode must contain a reference.")

        logits = (-per_reference / self.tau).masked_fill(
            ~mask, -torch.inf
        )

        return -self.tau * (
            torch.logsumexp(logits, dim=-1)
            - counts.to(per_reference.dtype).log()
        )


def pack_episodes(z, groups, active_groups, episodes):
    """
    Precompute descriptor distances.

    This keeps training tiny: PyTorch learns the metric, not the
    nondifferentiable connected-component extractor.
    """
    if not episodes:
        raise ValueError("No training episodes.")

    n = len(episodes)
    max_refs = max(len(e["refs"]) for e in episodes)
    g = len(active_groups)

    if max_refs == 0:
        raise ValueError("Episodes have no references.")

    positive = np.zeros((n, max_refs, g), dtype=np.float64)
    negative = np.zeros_like(positive)
    mask = np.zeros((n, max_refs), dtype=bool)

    for i, episode in enumerate(episodes):
        refs = episode["refs"]
        size = len(refs)

        positive[i, :size] = group_distances(
            z, episode["positive"], refs, groups, active_groups
        )
        negative[i, :size] = group_distances(
            z, episode["negative"], refs, groups, active_groups
        )
        mask[i, :size] = True

    return positive, negative, mask


def fit_weights(
    z,
    groups,
    active_groups,
    episodes,
    tau=1.0,
    regularization=0.1,
    *,
    epochs=300,
    lr=0.03,
    device="cpu",
    return_history=False,
):
    """
    Fits family weights from weak-label ranking episodes.

    Default return value matches the previous implementation:
        numpy array of weights

    With return_history=True:
        weights, history, torch_model
    """
    positive, negative, mask = pack_episodes(
        z, groups, active_groups, episodes
    )

    # Float64 is convenient for this very small numerical model.
    dtype = torch.float64
    positive = torch.as_tensor(positive, dtype=dtype, device=device)
    negative = torch.as_tensor(negative, dtype=dtype, device=device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device)

    model = GroupMetric(len(active_groups), tau=tau).to(
        device=device, dtype=dtype
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        positive_energy = model(positive, mask)
        negative_energy = model(negative, mask)

        ranking_loss = torch.nn.functional.softplus(
            positive_energy - negative_energy
        ).mean()

        penalty = regularization * (
            (model.weights - 1.0) ** 2
        ).mean()

        loss = ranking_loss + penalty

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        # Record the state corresponding to this loss, before the update.
        history.append({
            "epoch": epoch,
            "loss": float(loss.detach().cpu()),
            "ranking_loss": float(ranking_loss.detach().cpu()),
            "weights": model.weights.detach().cpu().numpy().copy(),
        })

        loss.backward()
        optimizer.step()

    model.eval()
    weights = model.weights.detach().cpu().numpy().copy()

    if return_history:
        return weights, history, model

    return weights


def save_model(
    path, mean, scale, thresholds, names, groups,
    active_groups, weights, tau,
):
    """
    Saves preprocessing and inference parameters.

    This is an inference artifact, not an optimizer checkpoint.
    """
    np.savez(
        path,
        mean=mean,
        scale=scale,
        thresholds=thresholds,
        names=names,
        groups=groups,
        active_groups=np.asarray(active_groups),
        weights=weights,
        tau=np.asarray(tau),
    )