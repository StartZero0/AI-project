"""
Global Sparsity Regularization for concept vocabulary control.

Implements Elastic-Net regularization on EMA of concept activations plus
minimum activation constraints to prevent vocabulary collapse.
"""

import logging
from typing import Dict, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class GlobalSparsityRegularizer(nn.Module):
    """
    Global sparsity regularizer using Elastic-Net on EMA concept activations.

    Combines:
    - L1 penalty for sparsity (encourages few active concepts globally)
    - L2 penalty for stability (prevents oscillations)
    - Minimum activation constraint (prevents vocabulary collapse)

    References:
    - Elastic-Net: https://academic.oup.com/biomet/article/88/2/389/269583
    """

    def __init__(self, k: int, ema_decay: float = 0.99, l1: float = 1e-2,
                 l2: float = 1e-2, min_rate: float = 0.02):
        super().__init__()

        self.k = k
        self.l1 = l1
        self.l2 = l2
        self.ema_decay = ema_decay
        self.min_rate = min_rate

        # EMA buffer for concept activation rates
        self.register_buffer("ema_mean", torch.zeros(k))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

        logger.info(f"GlobalSparsityRegularizer initialized: k={k}, l1={l1}, l2={l2}, min_rate={min_rate}")

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Compute global sparsity regularization loss.

        Args:
            probs: Per-sample concept probabilities [B, k]
                  (sigmoid(logits) or softmax marginals)

        Returns:
            loss: Scalar regularization loss
        """
        # Compute batch mean activation rates
        batch_mean = probs.mean(dim=0).detach()  # [k]

        # Update EMA with bias correction
        self.step_count += 1

        # Update EMA
        self.ema_mean.mul_(self.ema_decay).add_((1 - self.ema_decay) * batch_mean)

        # Bias correction for early training steps
        bias_correction = 1 - self.ema_decay ** self.step_count.item()
        corrected_ema = self.ema_mean / bias_correction

        # Elastic-Net penalty: L1 + L2
        l1_penalty = self.l1 * corrected_ema.abs().sum()
        l2_penalty = 0.5 * self.l2 * (corrected_ema ** 2).sum()
        elastic_net_loss = l1_penalty + l2_penalty

        # Minimum activation penalty (anti-collapse)
        # Penalize concepts that are used less than min_rate
        min_violation = torch.relu(self.min_rate - corrected_ema)
        min_activation_loss = min_violation.sum()

        total_loss = elastic_net_loss + min_activation_loss

        return total_loss

    def get_active_concepts(self, threshold: float = 0.01) -> torch.Tensor:
        """
        Get indices of currently active concepts.

        Args:
            threshold: Minimum activation rate to consider active

        Returns:
            active_indices: Indices of active concepts
        """
        bias_correction = 1 - self.ema_decay ** max(1, self.step_count.item())
        corrected_ema = self.ema_mean / bias_correction

        active_mask = corrected_ema > threshold
        active_indices = torch.nonzero(active_mask, as_tuple=True)[0]

        return active_indices

    def get_vocabulary_size(self, threshold: float = 0.01) -> int:
        """Get current effective vocabulary size"""
        return len(self.get_active_concepts(threshold))

    def get_statistics(self) -> Dict[str, float]:
        """Get current regularizer statistics"""
        bias_correction = 1 - self.ema_decay ** max(1, self.step_count.item())
        corrected_ema = self.ema_mean / bias_correction

        return {
            'vocab_size_001': self.get_vocabulary_size(0.01),
            'vocab_size_005': self.get_vocabulary_size(0.05),
            'mean_activation': corrected_ema.mean().item(),
            'max_activation': corrected_ema.max().item(),
            'min_activation': corrected_ema.min().item(),
            'l1_norm': corrected_ema.abs().sum().item(),
            'l2_norm': (corrected_ema ** 2).sum().item(),
            'step_count': self.step_count.item()
        }

    def reset_ema(self):
        """Reset EMA statistics (useful for ablation studies)"""
        self.ema_mean.zero_()
        self.step_count.zero_()
        logger.info("EMA statistics reset")

class LocalSparsityLoss(nn.Module):
    """
    Per-sample sparsity loss to complement global regularization.
    """

    def __init__(self, lambda_local: float = 1e-3):
        super().__init__()
        self.lambda_local = lambda_local

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample L1 sparsity loss.

        Args:
            probs: Per-sample concept probabilities [B, k]

        Returns:
            loss: Scalar sparsity loss
        """
        # L1 penalty on per-sample activations
        l1_per_sample = probs.sum(dim=1)  # [B]
        local_sparsity_loss = self.lambda_local * l1_per_sample.mean()

        return local_sparsity_loss

class TemperatureScheduler:
    """
    Cosine annealing temperature scheduler for Gumbel-Softmax.

    References:
    - SGDR: https://arxiv.org/abs/1608.03983
    """

    def __init__(self, tau_max: float = 1.0, tau_min: float = 0.1,
                 total_steps: int = 1000):
        self.tau_max = tau_max
        self.tau_min = tau_min
        self.total_steps = total_steps

    def get_temperature(self, step: int) -> float:
        """
        Get temperature at given step using cosine annealing.

        Args:
            step: Current training step

        Returns:
            temperature: Current temperature value
        """
        if step >= self.total_steps:
            return self.tau_min

        # Cosine annealing: tau(t) = tau_min + 0.5 * (tau_max - tau_min) * (1 + cos(π * t / T))
        progress = step / self.total_steps
        tau = self.tau_min + 0.5 * (self.tau_max - self.tau_min) * (1 + math.cos(math.pi * progress))

        return tau

    def get_schedule_info(self, step: int) -> Dict[str, float]:
        """Get current schedule information"""
        return {
            'step': step,
            'total_steps': self.total_steps,
            'progress': min(1.0, step / self.total_steps),
            'temperature': self.get_temperature(step)
        }