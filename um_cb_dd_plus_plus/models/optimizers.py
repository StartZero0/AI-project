"""
Stochastic Block Coordinate Descent optimizer for joint sparse coding
"""

import logging
from typing import Dict, Tuple, Callable, Optional
import math

import torch
import torch.nn as nn
import torch.optim as optim

from ..utils.exceptions import ConvergenceError

logger = logging.getLogger(__name__)

class StochasticBlockCoordinateDescent:
    """S-BCD optimizer with FISTA for U and manifold updates for C"""

    def __init__(self, model, lr_u: float = 0.01, lr_c: float = 0.001,
                 momentum: float = 0.9, max_inner_iters: int = 10):
        self.model = model
        self.lr_u = lr_u
        self.lr_c = lr_c
        self.momentum = momentum
        self.max_inner_iters = max_inner_iters

        # Optimizers for different parameter groups
        self.concept_optimizer = optim.Adam([
            {'params': [model.C_v, model.C_t], 'lr': lr_c}
        ])

        self.residual_optimizer = optim.Adam([
            {'params': model.psi_v.parameters()},
            {'params': model.psi_t.parameters()}
        ], lr=lr_c)

        logger.info(f"S-BCD optimizer initialized: lr_u={lr_u}, lr_c={lr_c}")

    def step_u_subproblem(self, h_v: torch.Tensor, h_t: torch.Tensor,
                         U: torch.Tensor, U_v: torch.Tensor, U_t: torch.Tensor,
                         lambda_l1: float, lambda_residual: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve U-subproblem using FISTA with proper soft-thresholding"""

        # Get current concept dictionaries (normalized)
        C_v_orth, C_t_orth = self.model.get_concept_dictionaries()

        # Normalize dictionary columns to unit L2 norm for consistent lambda_1 meaning
        C_v_norm = C_v_orth / (torch.norm(C_v_orth, dim=0, keepdim=True) + 1e-8)
        C_t_norm = C_t_orth / (torch.norm(C_t_orth, dim=0, keepdim=True) + 1e-8)

        # Adaptive lambda_1 based on median of |C^T X_w|
        with torch.no_grad():
            scores_v = torch.abs(C_v_norm.T @ h_v.T)  # [k, N]
            scores_t = torch.abs(C_t_norm.T @ h_t.T)  # [k, N]
            median_score = torch.median(torch.cat([scores_v.flatten(), scores_t.flatten()]))
            adaptive_lambda_l1 = 0.25 * median_score.item()  # α = 0.25 for target sparsity

        # Use adaptive lambda if it's reasonable, otherwise fall back to provided
        if adaptive_lambda_l1 > 1e-6:
            lambda_l1 = adaptive_lambda_l1

        logger.debug(f"FISTA: adaptive_lambda_l1={adaptive_lambda_l1:.6f}, using lambda_l1={lambda_l1:.6f}")

        # Compute Lipschitz constants for FISTA
        with torch.no_grad():
            # For U: L = ||C_v^T C_v||_2 + ||C_t^T C_t||_2 + lambda_residual
            from ..utils.mps_safelinalg import mps_safe_norm
            L_v = mps_safe_norm(C_v_norm.T @ C_v_norm, ord=2)
            L_t = mps_safe_norm(C_t_norm.T @ C_t_norm, ord=2)
            L_U = L_v + L_t + lambda_residual

            # For residuals: L = I + lambda_residual (identity reconstruction)
            L_res = 1.0 + lambda_residual

        # FISTA for U (shared activations)
        U_new = self._fista_step(
            U, h_v, h_t, C_v_norm, C_t_norm, L_U, lambda_l1, lambda_residual,
            is_shared=True
        )

        # FISTA for U_v (vision residuals)
        U_v_new = self._fista_step_residual(
            U_v, U_new, h_v, 'vision', L_res, 0.0, lambda_residual  # No L1 on residuals
        )

        # FISTA for U_t (text residuals)
        U_t_new = self._fista_step_residual(
            U_t, U_new, h_t, 'text', L_res, 0.0, lambda_residual  # No L1 on residuals
        )

        return U_new.detach(), U_v_new.detach(), U_t_new.detach()

    def _fista_step(self, U: torch.Tensor, h_v: torch.Tensor, h_t: torch.Tensor,
                   C_v: torch.Tensor, C_t: torch.Tensor, L: float,
                   lambda_l1: float, lambda_l2: float, is_shared: bool) -> torch.Tensor:
        """FISTA step with exact soft-thresholding"""

        # Initialize FISTA variables
        U_k = U.clone()
        Y_k = U.clone()
        t_k = 1.0

        for _ in range(self.max_inner_iters):
            # Compute gradient at Y_k
            # Reconstruction terms: C_v @ U - h_v and C_t @ U - h_t
            recon_v = C_v @ Y_k.T - h_v.T  # [d_v, N]
            recon_t = C_t @ Y_k.T - h_t.T  # [d_t, N]

            # Gradient: C_v^T @ recon_v + C_t^T @ recon_t + lambda_l2 * Y_k
            grad = (C_v.T @ recon_v + C_t.T @ recon_t).T + lambda_l2 * Y_k  # [N, k]

            # Proximal gradient step
            Z_k = Y_k - grad / L

            # Soft-thresholding (proximal operator for L1)
            threshold = lambda_l1 / L
            U_k_new = self._soft_threshold(Z_k, threshold)

            # FISTA momentum update
            t_k_new = (1 + math.sqrt(1 + 4 * t_k**2)) / 2
            beta_k = (t_k - 1) / t_k_new

            Y_k = U_k_new + beta_k * (U_k_new - U_k)

            # Update
            U_k = U_k_new
            t_k = t_k_new

        return U_k

    def _fista_step_residual(self, U_res: torch.Tensor, U_shared: torch.Tensor,
                           h: torch.Tensor, modality: str, L: float,
                           lambda_l1: float, lambda_l2: float) -> torch.Tensor:
        """FISTA step for residual activations"""

        # Initialize FISTA variables
        U_k = U_res.clone()
        Y_k = U_res.clone()
        t_k = 1.0

        for _ in range(self.max_inner_iters):
            # Compute residual reconstruction via MLP
            if modality == 'vision':
                residual_input = torch.cat([U_shared, Y_k], dim=1)
                residual_recon = self.model.psi_v(residual_input)
            else:  # text
                residual_input = torch.cat([U_shared, Y_k], dim=1)
                residual_recon = self.model.psi_t(residual_input)

            # Gradient computation (simplified - using reconstruction error)
            recon_error = residual_recon - h

            # Approximate gradient w.r.t. U_res (simplified)
            grad = lambda_l2 * Y_k  # L2 penalty only for residuals

            # Proximal gradient step
            Z_k = Y_k - grad / L

            # Soft-thresholding if L1 penalty applied
            if lambda_l1 > 0:
                threshold = lambda_l1 / L
                U_k_new = self._soft_threshold(Z_k, threshold)
            else:
                U_k_new = Z_k

            # FISTA momentum update
            t_k_new = (1 + math.sqrt(1 + 4 * t_k**2)) / 2
            beta_k = (t_k - 1) / t_k_new

            Y_k = U_k_new + beta_k * (U_k_new - U_k)

            # Update
            U_k = U_k_new
            t_k = t_k_new

        return U_k

    def _soft_threshold(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        """Soft-thresholding operator: S_τ(x) = sign(x) * max(|x| - τ, 0)"""
        result = torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0.0)

        # Debug: check sparsity
        sparsity_before = (x.abs() < 1e-6).float().mean().item()
        sparsity_after = (result.abs() < 1e-6).float().mean().item()
        logger.debug(f"Soft-threshold: threshold={threshold:.6f}, sparsity before={sparsity_before:.4f}, after={sparsity_after:.4f}")

        return result

    def step_c_subproblem(self, h_v: torch.Tensor, h_t: torch.Tensor,
                         U: torch.Tensor, U_v: torch.Tensor, U_t: torch.Tensor,
                         sigma_vt_w: torch.Tensor, hyperparams: Dict[str, float]):
        """Update concept dictionaries using manifold optimization"""

        # Zero gradients
        self.concept_optimizer.zero_grad()
        self.residual_optimizer.zero_grad()

        # Forward pass
        outputs = self.model(h_v, h_t, U, U_v, U_t)

        # Compute loss
        losses = self.model.compute_loss(outputs, h_v, h_t, U, U_v, U_t, sigma_vt_w, hyperparams)

        # Backward pass
        losses['total_loss'].backward()

        # Apply gradients with manifold constraints
        self._apply_manifold_gradients()

        # Update parameters
        self.concept_optimizer.step()
        self.residual_optimizer.step()

        # Project back to Stiefel manifold
        self._project_to_stiefel()

        return losses

    def _apply_manifold_gradients(self):
        """Apply gradients with Stiefel manifold constraints"""
        # Project gradients to tangent space of Stiefel manifold
        # For matrix C on Stiefel manifold, tangent space projection is:
        # G_tangent = G - C * sym(C^T * G)

        with torch.no_grad():
            if self.model.C_v.grad is not None:
                C_v = self.model.C_v.data
                G_v = self.model.C_v.grad.data

                # Symmetric part: sym(C^T * G) = 0.5 * (C^T * G + G^T * C)
                CtG_v = C_v.T @ G_v
                sym_CtG_v = 0.5 * (CtG_v + CtG_v.T)

                # Project to tangent space
                G_tangent_v = G_v - C_v @ sym_CtG_v
                self.model.C_v.grad.data = G_tangent_v

            if self.model.C_t.grad is not None:
                C_t = self.model.C_t.data
                G_t = self.model.C_t.grad.data

                # Symmetric part
                CtG_t = C_t.T @ G_t
                sym_CtG_t = 0.5 * (CtG_t + CtG_t.T)

                # Project to tangent space
                G_tangent_t = G_t - C_t @ sym_CtG_t
                self.model.C_t.grad.data = G_tangent_t

    def _project_to_stiefel(self):
        """Project concept matrices back to Stiefel manifold using QR decomposition"""
        with torch.no_grad():
            # QR retraction for Stiefel manifold with MPS fallback
            from ..utils.mps_safelinalg import mps_safe_qr
            Q_v = mps_safe_qr(self.model.C_v.data, mode='reduced', no_grad=True)
            Q_t = mps_safe_qr(self.model.C_t.data, mode='reduced', no_grad=True)

            self.model.C_v.data.copy_(Q_v)
            self.model.C_t.data.copy_(Q_t)

    def update_procrustes(self):
        """Update Procrustes matrix"""
        self.model.update_procrustes()

    def get_learning_rates(self) -> Dict[str, float]:
        """Get current learning rates"""
        return {
            'lr_u': self.lr_u,
            'lr_c': self.lr_c
        }

    def set_learning_rates(self, lr_u: Optional[float] = None, lr_c: Optional[float] = None):
        """Set learning rates"""
        if lr_u is not None:
            self.lr_u = lr_u

        if lr_c is not None:
            self.lr_c = lr_c
            for param_group in self.concept_optimizer.param_groups:
                param_group['lr'] = lr_c
            for param_group in self.residual_optimizer.param_groups:
                param_group['lr'] = lr_c