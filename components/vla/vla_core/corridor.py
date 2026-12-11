"""Sparse trajectory anchors and the corridor constraint.

The action chunk carries translational increments in its first three channels.
Cumulative sums over those channels give the end-effector positions visited by
the chunk. K sparse anchors supervise the coarse trajectory, and a tolerance
tube around the linear interpolation between anchors penalises deviations
inside the chunk. Both terms are computed in normalised action space.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def anchor_indices(horizon: int, count: int, device: torch.device) -> torch.Tensor:
    count = max(1, min(count, horizon))
    indices = torch.linspace(0, horizon - 1, count, device=device).round().long()
    return indices.unique()


def cumulative_positions(actions: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(actions[..., :3], dim=-2)


def interpolate(reference_points: torch.Tensor, anchors: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    horizon = reference_points.shape[1]
    steps = torch.arange(horizon, device=reference_points.device, dtype=reference_points.dtype)
    index = indices.to(reference_points.dtype)
    if index.numel() == 1:
        return anchors[:, :1].expand(-1, horizon, -1)
    segment = torch.searchsorted(index, steps, right=True) - 1
    segment = segment.clamp(0, index.numel() - 2)
    next_segment = (segment + 1).clamp(max=index.numel() - 1)
    span = (index[next_segment] - index[segment]).clamp(min=1.0)
    weight = ((steps - index[segment]) / span).clamp(0.0, 1.0)[None, :, None]
    left = anchors[:, segment]
    right = anchors[:, next_segment]
    return left * (1.0 - weight) + right * weight


def corridor_terms(
    predicted_actions: torch.Tensor,
    target_actions: torch.Tensor,
    anchor_count: int = 3,
    radius: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    horizon = predicted_actions.shape[1]
    indices = anchor_indices(horizon, anchor_count, predicted_actions.device)
    predicted = cumulative_positions(predicted_actions)
    target = cumulative_positions(target_actions)
    anchor_loss = F.smooth_l1_loss(predicted[:, indices], target[:, indices])
    reference = interpolate(predicted, predicted[:, indices], indices)
    distance = torch.linalg.vector_norm(predicted - reference, dim=-1)
    corridor_loss = F.relu(distance - radius).pow(2).mean()
    return anchor_loss, corridor_loss
