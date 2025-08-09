"""
Gumbel-Top-K without replacement with straight-through estimator.

Implements differentiable Top-K selection using Gumbel noise and mask-out strategy
to ensure no duplicates, with straight-through gradients for training.
"""

import logging
from typing import Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class GumbelTopKWithoutReplacement(nn.Module):
    """
    Differentiable Top-K selection without replacement using Gumbel-Softmax.

    Uses mask-out strategy to prevent duplicates and straight-through estimator
    for gradient flow during training.

    References:
    - Gumbel-Softmax: https://arxiv.org/abs/1611.01144
    - Top-K without replacement: https://proceedings.mlr.press/v97/kool19a.html
    """

    def __init__(self, straight_through: bool = True):
        super().__init__()
        self.straight_through = straight_through

    def forward(self, logits: torch.Tensor, k: int, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable Top-K selection without replacement.

        Args:
            logits: Input logits [B, C]
            k: Number of elements to select
            tau: Temperature parameter (higher = softer)

        Returns:
            soft_one_hot: Soft assignment matrix [B, K, C] (differentiable)
            hard_indices: Hard selected indices [B, K] (no duplicates)
        """
        batch_size, num_concepts = logits.shape
        device = logits.device

        # Numerical stability: subtract max
        logits_stable = logits - logits.max(dim=-1, keepdim=True)[0]

        # Initialize outputs
        soft_assignments = []
        hard_indices = []

        # Current logits (will be masked after each selection)
        current_logits = logits_stable.clone()

        # Sequential Top-K selection without replacement
        for step in range(k):
            # Add Gumbel noise for stochastic selection
            gumbel_noise = self._sample_gumbel(current_logits.shape, device)
            perturbed_logits = current_logits + gumbel_noise

            # Soft selection via Gumbel-Softmax
            soft_probs = F.softmax(perturbed_logits / tau, dim=-1)  # [B, C]

            # Hard selection (argmax)
            hard_idx = perturbed_logits.argmax(dim=-1)  # [B]

            # Create one-hot for hard selection
            hard_one_hot = F.one_hot(hard_idx, num_concepts).float()  # [B, C]

            if self.straight_through:
                # Straight-through: forward uses hard, backward uses soft
                selection = hard_one_hot + soft_probs - soft_probs.detach()
            else:
                selection = soft_probs

            soft_assignments.append(selection)
            hard_indices.append(hard_idx)

            # Mask out selected indices for next iteration (prevent duplicates)
            mask = torch.ones_like(current_logits)
            mask.scatter_(1, hard_idx.unsqueeze(1), 0.0)
            current_logits = current_logits + (mask - 1.0) * 1e9  # Set selected to -inf

        # Stack results
        soft_one_hot = torch.stack(soft_assignments, dim=1)  # [B, K, C]
        hard_indices = torch.stack(hard_indices, dim=1)      # [B, K]

        return soft_one_hot, hard_indices

    def _sample_gumbel(self, shape: torch.Size, device: torch.device, eps: float = 1e-20) -> torch.Tensor:
        """Sample from Gumbel(0, 1) distribution"""
        uniform = torch.rand(shape, device=device)
        return -torch.log(-torch.log(uniform + eps) + eps)

class GumbelTopKSampler:
    """
    Utility class for sampling and validation of Gumbel-Top-K.
    """

    @staticmethod
    def validate_no_duplicates(hard_indices: torch.Tensor) -> bool:
        """
        Validate that hard indices contain no duplicates within each batch.

        Args:
            hard_indices: [B, K] tensor of selected indices

        Returns:
            True if no duplicates found
        """
        batch_size, k = hard_indices.shape

        for b in range(batch_size):
            indices = hard_indices[b].cpu().numpy()
            if len(set(indices)) != len(indices):
                return False

        return True

    @staticmethod
    def compute_effective_sparsity(soft_one_hot: torch.Tensor) -> torch.Tensor:
        """
        Compute effective number of active concepts per sample.

        Args:
            soft_one_hot: [B, K, C] soft assignment matrix

        Returns:
            effective_k: [B] effective number of active concepts per sample
        """
        # Sum over K dimension to get per-concept weights, then count non-zero
        concept_weights = soft_one_hot.sum(dim=1)  # [B, C]
        effective_k = (concept_weights > 1e-6).float().sum(dim=1)  # [B]

        return effective_k

    @staticmethod
    def test_gradient_flow(logits: torch.Tensor, gumbel_topk: GumbelTopKWithoutReplacement,
                          k: int, tau: float) -> bool:
        """
        Test that gradients flow through the straight-through estimator.

        Args:
            logits: Input logits requiring gradients
            gumbel_topk: GumbelTopK module
            k: Number of selections
            tau: Temperature

        Returns:
            True if gradients are non-zero
        """
        logits.requires_grad_(True)

        soft_one_hot, hard_indices = gumbel_topk(logits, k, tau)

        # Compute a simple loss on the soft assignments
        loss = soft_one_hot.sum()
        loss.backward()

        # Check if gradients are non-zero
        has_gradients = logits.grad is not None and logits.grad.abs().sum() > 1e-8

        return has_gradients