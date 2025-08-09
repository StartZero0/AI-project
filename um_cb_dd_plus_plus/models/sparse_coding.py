"""
Joint sparse coding with CCA-consistent alignment
"""

import logging
from typing import Dict, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from ..utils.exceptions import ConvergenceError

logger = logging.getLogger(__name__)

class SpectralNormMLP(nn.Module):
    """MLP with spectral normalization"""

    def __init__(self, input_dim: int, output_dim: int, num_layers: int = 2, hidden_dim: int = None):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = max(input_dim, output_dim)

        layers = []

        if num_layers == 1:
            layers.append(spectral_norm(nn.Linear(input_dim, output_dim)))
        else:
            # First layer
            layers.append(spectral_norm(nn.Linear(input_dim, hidden_dim)))
            layers.append(nn.ReLU())

            # Hidden layers
            for _ in range(num_layers - 2):
                layers.append(spectral_norm(nn.Linear(hidden_dim, hidden_dim)))
                layers.append(nn.ReLU())

            # Output layer
            layers.append(spectral_norm(nn.Linear(hidden_dim, output_dim)))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class JointSparseCoding(nn.Module):
    """Joint sparse coding with CCA-consistent alignment"""

    def __init__(self, d_v: int, d_t: int, k: int, k_res: int = 64):
        super().__init__()

        self.d_v = d_v
        self.d_t = d_t
        self.k = k
        self.k_res = k_res

        # Concept dictionaries on Stiefel manifold (orthogonal)
        self.C_v = nn.Parameter(torch.randn(d_v, k))
        self.C_t = nn.Parameter(torch.randn(d_t, k))

        # Initialize with orthogonal matrices
        nn.init.orthogonal_(self.C_v)
        nn.init.orthogonal_(self.C_t)

        # Residual MLPs with spectral normalization
        # Input: [U, U_v] -> Output: r_v ∈ R^{d_v} where U_v ∈ R^{k_res}
        self.psi_v = SpectralNormMLP(k + k_res, d_v, 2)
        # Input: [U, U_t] -> Output: r_t ∈ R^{d_t} where U_t ∈ R^{k_res}
        self.psi_t = SpectralNormMLP(k + k_res, d_t, 2)

        # Procrustes alignment matrix
        self.Q = nn.Parameter(torch.eye(k))

        logger.info(f"JointSparseCoding initialized: d_v={d_v}, d_t={d_t}, k={k}, k_res={k_res}")

    def forward(self, h_v: torch.Tensor, h_t: torch.Tensor,
                U: torch.Tensor, U_v: torch.Tensor, U_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass"""

        # Ensure concept dictionaries are orthogonal (keep in computation graph)
        from ..utils.mps_safelinalg import mps_safe_qr
        C_v_orth = mps_safe_qr(self.C_v, mode='reduced', no_grad=False)
        C_t_orth = mps_safe_qr(self.C_t, mode='reduced', no_grad=False)

        # Compute concept reconstructions
        concept_recon_v = U @ C_v_orth.T  # [N, d_v]
        concept_recon_t = U @ C_t_orth.T  # [N, d_t]

        # Compute residual reconstructions
        residual_input_v = torch.cat([U, U_v], dim=1)  # [N, k + k_res]
        residual_input_t = torch.cat([U, U_t], dim=1)  # [N, k + k_res]

        residual_recon_v = self.psi_v(residual_input_v)  # [N, d_v]
        residual_recon_t = self.psi_t(residual_input_t)  # [N, d_t]

        # Total reconstruction
        recon_v = concept_recon_v + residual_recon_v
        recon_t = concept_recon_t + residual_recon_t

        return {
            'recon_v': recon_v,
            'recon_t': recon_t,
            'concept_recon_v': concept_recon_v,
            'concept_recon_t': concept_recon_t,
            'residual_recon_v': residual_recon_v,
            'residual_recon_t': residual_recon_t,
            'C_v_orth': C_v_orth,
            'C_t_orth': C_t_orth
        }

    def compute_loss(self, outputs: Dict[str, torch.Tensor],
                    h_v: torch.Tensor, h_t: torch.Tensor,
                    U: torch.Tensor, U_v: torch.Tensor, U_t: torch.Tensor,
                    sigma_vt_w: torch.Tensor, hyperparams: Dict[str, float]) -> Dict[str, torch.Tensor]:
        """Compute complete loss function"""

        # Reconstruction loss
        recon_loss_v = F.mse_loss(outputs['recon_v'], h_v)
        recon_loss_t = F.mse_loss(outputs['recon_t'], h_t)
        recon_loss = recon_loss_v + recon_loss_t

        # L1 sparsity on shared activations
        l1_loss = hyperparams['lambda_l1'] * torch.norm(U, p=1)

        # L2 penalty on residual activations
        residual_loss = hyperparams['lambda_residual'] * (
            torch.norm(U_v, p='fro')**2 + torch.norm(U_t, p='fro')**2
        )

        # CCA-consistent alignment loss
        C_v_orth = outputs['C_v_orth']
        C_t_orth = outputs['C_t_orth']
        cca_loss = -hyperparams['lambda_cca'] * torch.trace(C_v_orth.T @ sigma_vt_w @ C_t_orth)

        # Orthogonality constraints
        orth_loss_v = torch.norm(C_v_orth.T @ C_v_orth - torch.eye(self.k).to(C_v_orth.device), p='fro')**2
        orth_loss_t = torch.norm(C_t_orth.T @ C_t_orth - torch.eye(self.k).to(C_t_orth.device), p='fro')**2
        orth_loss = hyperparams['lambda_orthogonality'] * 0.5 * (orth_loss_v + orth_loss_t)

        # Procrustes tying penalty
        procrustes_loss = hyperparams['lambda_procrustes'] * torch.norm(C_v_orth - C_t_orth @ self.Q, p='fro')**2

        # Residual orthogonality (ensure residuals are orthogonal to concepts)
        residual_orth_v = torch.norm(C_v_orth.T @ outputs['residual_recon_v'].T, p='fro')**2
        residual_orth_t = torch.norm(C_t_orth.T @ outputs['residual_recon_t'].T, p='fro')**2
        residual_orth_loss = hyperparams.get('lambda_residual_orth', 0.01) * (residual_orth_v + residual_orth_t)

        # Jacobian penalty (optional, simplified version)
        jacobian_loss = torch.tensor(0.0, device=h_v.device)
        if hyperparams.get('lambda_jacobian', 0) > 0:
            jacobian_loss = self._compute_jacobian_penalty(outputs, U, U_v, U_t) * hyperparams['lambda_jacobian']

        # Total loss
        total_loss = (recon_loss + l1_loss + residual_loss + cca_loss +
                     orth_loss + procrustes_loss + residual_orth_loss + jacobian_loss)

        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'l1_loss': l1_loss,
            'residual_loss': residual_loss,
            'cca_loss': cca_loss,
            'orth_loss': orth_loss,
            'procrustes_loss': procrustes_loss,
            'residual_orth_loss': residual_orth_loss,
            'jacobian_loss': jacobian_loss
        }

    def _orthogonalize(self, matrix: torch.Tensor) -> torch.Tensor:
        """Orthogonalize matrix columns using QR decomposition with explicit CPU hop for MPS"""
        dev = matrix.device
        if dev.type == "mps":
            # Force CPU for QR - MPS QR doesn't auto-fallback reliably
            Q, _ = torch.linalg.qr(matrix.cpu(), mode='reduced')
            return Q.to(dev)
        else:
            Q, _ = torch.linalg.qr(matrix, mode='reduced')
            return Q

    def _normalize_columns(self, matrix: torch.Tensor) -> torch.Tensor:
        """Normalize columns to unit L2 norm"""
        norms = torch.norm(matrix, dim=0, keepdim=True)
        return matrix / (norms + 1e-8)

    def _compute_jacobian_penalty(self, outputs: Dict[str, torch.Tensor],
                                 U: torch.Tensor, U_v: torch.Tensor, U_t: torch.Tensor) -> torch.Tensor:
        """Compute simplified Jacobian penalty"""
        try:
            # Simplified version - compute gradient norm of residual outputs w.r.t. inputs
            residual_input_v = torch.cat([U, U_v], dim=1)
            residual_input_t = torch.cat([U, U_t], dim=1)

            # Enable gradients
            residual_input_v = residual_input_v.detach().requires_grad_(True)
            residual_input_t = residual_input_t.detach().requires_grad_(True)

            # Forward pass
            residual_out_v = self.psi_v(residual_input_v)
            residual_out_t = self.psi_t(residual_input_t)

            # Compute gradients
            grad_v = torch.autograd.grad(
                residual_out_v.sum(), residual_input_v,
                create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            grad_t = torch.autograd.grad(
                residual_out_t.sum(), residual_input_t,
                create_graph=True, retain_graph=True, allow_unused=True
            )[0]

            # Handle None gradients
            if grad_v is None:
                grad_v = torch.zeros_like(residual_input_v)
            if grad_t is None:
                grad_t = torch.zeros_like(residual_input_t)

            # Jacobian penalty
            jacobian_penalty = torch.norm(grad_v, p='fro')**2 + torch.norm(grad_t, p='fro')**2

            return jacobian_penalty

        except Exception as e:
            # If Jacobian computation fails, return zero penalty
            logger.warning(f"Jacobian penalty computation failed: {e}")
            return torch.tensor(0.0, device=U.device)

    def update_procrustes(self):
        """Update Procrustes matrix Q using SVD (classic solution)"""
        with torch.no_grad():
            # Get orthogonalized dictionaries
            C_v_orth = self._orthogonalize(self.C_v)
            C_t_orth = self._orthogonalize(self.C_t)

            # Robust Procrustes: minimize ||C_v - C_t @ Q||_F^2 with numerical stability
            M = C_t_orth.T @ C_v_orth  # Cross-covariance matrix [k, k]

            try:
                # Primary: CPU/float64 SVD with rank guards and jitter
                from ..utils.mps_safelinalg import safe_procrustes
                self.Q.data = safe_procrustes(M, rel_rank_tol=1e-6, jitters=(0.0, 1e-6, 1e-4))

            except Exception as e:
                # Fallback: Newton-Schulz polar decomposition on-device
                logging.warning(f"Procrustes SVD failed ({e}), using polar decomposition fallback")
                try:
                    from ..utils.mps_safelinalg import polar_orthogonal
                    self.Q.data = polar_orthogonal(M, iters=12)
                except Exception as e2:
                    # Ultimate fallback: identity matrix
                    logging.warning(f"All Procrustes methods failed ({e2}), using identity")
                    self.Q.data = torch.eye(self.Q.shape[0], self.Q.shape[1],
                                          device=self.Q.device, dtype=self.Q.dtype)

            # Log alignment quality
            alignment_error = torch.norm(C_v_orth - C_t_orth @ self.Q, p='fro').item()
            logger.debug(f"Procrustes alignment error: {alignment_error:.6f}")

    def get_concept_dictionaries(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get orthogonalized concept dictionaries (out-of-graph projection)"""
        with torch.no_grad():
            return self._orthogonalize(self.C_v), self._orthogonalize(self.C_t)