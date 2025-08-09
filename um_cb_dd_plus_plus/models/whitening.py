"""
Stabilized whitening transform with Ledoit-Wolf covariance estimation
"""

import logging
from typing import Tuple, Optional
import numpy as np

import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from ..utils.exceptions import WhiteningError

logger = logging.getLogger(__name__)

class WhiteningTransform:
    """Stabilized whitening with Ledoit-Wolf covariance estimation and optional PCA reduction"""

    def __init__(self, regularization: float = 1e-5, use_correlation: bool = True, pca_dim: Optional[int] = None):
        self.regularization = regularization
        self.use_correlation = use_correlation  # Use ZCA-cor for better stability
        self.pca_dim = pca_dim  # Optional PCA dimensionality reduction for p>>n stability
        self.W_v = None  # Vision whitening matrix
        self.W_t = None  # Text whitening matrix
        self.mean_v = None  # Vision mean
        self.mean_t = None  # Text mean
        self.std_v = None  # Vision std (for correlation whitening)
        self.std_t = None  # Text std (for correlation whitening)
        self.pca_v = None  # Vision PCA transformer
        self.pca_t = None  # Text PCA transformer
        self.fitted = False

    def fit(self, features_v: torch.Tensor, features_t: torch.Tensor):
        """Fit whitening transform on features with optional PCA reduction"""
        logger.info(f"Fitting whitening transform (correlation={self.use_correlation}, pca_dim={self.pca_dim})...")

        try:
            # Convert to numpy for sklearn (use float64 on CPU for numerical stability)
            A_v = features_v.cpu().numpy().astype(np.float64)
            A_t = features_t.cpu().numpy().astype(np.float64)

            # Center the data
            self.mean_v = torch.from_numpy(A_v.mean(axis=0)).float()
            self.mean_t = torch.from_numpy(A_t.mean(axis=0)).float()

            A_v_centered = A_v - A_v.mean(axis=0)
            A_t_centered = A_t - A_t.mean(axis=0)

            # Apply PCA dimensionality reduction if specified (for p>>n stability)
            if self.pca_dim is not None:
                logger.info(f"Applying randomized PCA reduction: {A_v.shape[1]}D → {self.pca_dim}D")

                # Use randomized PCA for efficiency and numerical stability
                self.pca_v = PCA(n_components=self.pca_dim, svd_solver='randomized', random_state=42)
                self.pca_t = PCA(n_components=self.pca_dim, svd_solver='randomized', random_state=42)

                A_v_centered = self.pca_v.fit_transform(A_v_centered)
                A_t_centered = self.pca_t.fit_transform(A_t_centered)

                # Log explained variance for diagnostics
                logger.info(f"PCA explained variance - Vision: {self.pca_v.explained_variance_ratio_.sum():.4f}, "
                           f"Text: {self.pca_t.explained_variance_ratio_.sum():.4f}")

            if self.use_correlation:
                # ZCA-cor: standardize to unit variance first for better stability
                logger.info("Using correlation-based whitening (ZCA-cor)...")
                self.std_v = torch.from_numpy(A_v_centered.std(axis=0) + 1e-8).float()
                self.std_t = torch.from_numpy(A_t_centered.std(axis=0) + 1e-8).float()

                # Standardize
                A_v_std = A_v_centered / (A_v_centered.std(axis=0) + 1e-8)
                A_t_std = A_t_centered / (A_t_centered.std(axis=0) + 1e-8)

                # Compute correlation matrices
                corr_v = np.corrcoef(A_v_std.T)
                corr_t = np.corrcoef(A_t_std.T)

                # Handle NaN/inf in correlation matrices
                corr_v = np.nan_to_num(corr_v, nan=0.0, posinf=1.0, neginf=-1.0)
                corr_t = np.nan_to_num(corr_t, nan=0.0, posinf=1.0, neginf=-1.0)

                # Eigenvalue decomposition of correlation matrices
                eigvals_v, eigvecs_v = np.linalg.eigh(corr_v)
                eigvals_t, eigvecs_t = np.linalg.eigh(corr_t)

            else:
                # Standard ZCA with covariance
                logger.info("Computing Ledoit-Wolf covariance estimates...")
                lw_v = LedoitWolf()
                lw_t = LedoitWolf()

                cov_v = lw_v.fit(A_v_centered).covariance_
                cov_t = lw_t.fit(A_t_centered).covariance_

                # Log condition numbers and shrinkage for diagnostics
                cond_v = np.linalg.cond(cov_v)
                cond_t = np.linalg.cond(cov_t)
                logger.info(f"Covariance condition numbers - Vision: {cond_v:.2e}, Text: {cond_t:.2e}")
                logger.info(f"Ledoit-Wolf shrinkage intensities - Vision: {lw_v.shrinkage_:.4f}, Text: {lw_t.shrinkage_:.4f}")

                # Eigenvalue decomposition
                eigvals_v, eigvecs_v = np.linalg.eigh(cov_v)
                eigvals_t, eigvecs_t = np.linalg.eigh(cov_t)

            # Floor eigenvalues for numerical stability
            eigvals_v = self._eigenvalue_floor(eigvals_v, self.regularization)
            eigvals_t = self._eigenvalue_floor(eigvals_t, self.regularization)

            logger.info("Computing whitening matrices...")
            # Compute whitening matrices: W = V * D^(-1/2) * V^T
            inv_sqrt_eigvals_v = 1.0 / np.sqrt(eigvals_v)
            inv_sqrt_eigvals_t = 1.0 / np.sqrt(eigvals_t)

            self.W_v = torch.from_numpy(
                eigvecs_v @ np.diag(inv_sqrt_eigvals_v) @ eigvecs_v.T
            ).float()

            self.W_t = torch.from_numpy(
                eigvecs_t @ np.diag(inv_sqrt_eigvals_t) @ eigvecs_t.T
            ).float()

            self.fitted = True

            # Validate whitening quality
            self._validate_whitening(features_v, features_t)

            logger.info("Whitening transform fitted successfully")

        except Exception as e:
            logger.error(f"Failed to fit whitening transform: {e}")
            raise WhiteningError(f"Failed to fit whitening transform: {e}")

    def transform(self, features_v: torch.Tensor, features_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply whitening transform with optional PCA"""
        if not self.fitted:
            raise WhiteningError("Whitening transform not fitted")

        # Center
        features_v_centered = features_v - self.mean_v.to(features_v.device)
        features_t_centered = features_t - self.mean_t.to(features_t.device)

        # Apply PCA reduction if fitted
        if self.pca_dim is not None:
            # Convert to numpy for sklearn, apply PCA, convert back
            features_v_centered = torch.from_numpy(
                self.pca_v.transform(features_v_centered.cpu().numpy().astype(np.float64))
            ).float().to(features_v.device)
            features_t_centered = torch.from_numpy(
                self.pca_t.transform(features_t_centered.cpu().numpy().astype(np.float64))
            ).float().to(features_t.device)

        if self.use_correlation:
            # Standardize first (for correlation whitening)
            features_v_std = features_v_centered / self.std_v.to(features_v.device)
            features_t_std = features_t_centered / self.std_t.to(features_t.device)

            # Apply correlation whitening
            whitened_v = features_v_std @ self.W_v.to(features_v.device)
            whitened_t = features_t_std @ self.W_t.to(features_t.device)
        else:
            # Standard covariance whitening
            whitened_v = features_v_centered @ self.W_v.to(features_v.device)
            whitened_t = features_t_centered @ self.W_t.to(features_t.device)

        return whitened_v, whitened_t

    def inverse_transform(self, whitened_v: torch.Tensor, whitened_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply inverse whitening transform"""
        if not self.fitted:
            raise WhiteningError("Whitening transform not fitted")

        # Compute inverse whitening matrices
        W_v_inv = torch.linalg.pinv(self.W_v).to(whitened_v.device)
        W_t_inv = torch.linalg.pinv(self.W_t).to(whitened_t.device)

        # Apply inverse transform
        if self.use_correlation:
            # Inverse correlation whitening
            features_v_std = whitened_v @ W_v_inv
            features_t_std = whitened_t @ W_t_inv

            # Un-standardize
            features_v_centered = features_v_std * self.std_v.to(whitened_v.device)
            features_t_centered = features_t_std * self.std_t.to(whitened_t.device)
        else:
            # Standard inverse transform
            features_v_centered = whitened_v @ W_v_inv
            features_t_centered = whitened_t @ W_t_inv

        # Inverse PCA if applied
        if self.pca_dim is not None:
            # Convert to numpy for sklearn, apply inverse PCA, convert back
            features_v_centered = torch.from_numpy(
                self.pca_v.inverse_transform(features_v_centered.cpu().numpy().astype(np.float64))
            ).float().to(whitened_v.device)
            features_t_centered = torch.from_numpy(
                self.pca_t.inverse_transform(features_t_centered.cpu().numpy().astype(np.float64))
            ).float().to(whitened_t.device)

        # Add back mean
        features_v = features_v_centered + self.mean_v.to(whitened_v.device)
        features_t = features_t_centered + self.mean_t.to(whitened_t.device)

        return features_v, features_t

    def _eigenvalue_floor(self, eigenvals: np.ndarray, floor: float) -> np.ndarray:
        """Apply eigenvalue flooring for numerical stability"""
        return np.maximum(eigenvals, floor)

    def _validate_whitening(self, features_v: torch.Tensor, features_t: torch.Tensor):
        """Validate whitening quality with correct metrics"""
        logger.info("Validating whitening quality...")

        # Apply whitening
        whitened_v, whitened_t = self.transform(features_v, features_t)

        # Check if covariance is approximately identity
        cov_v = torch.cov(whitened_v.T)
        cov_t = torch.cov(whitened_t.T)

        d_v, d_t = cov_v.shape[0], cov_t.shape[0]
        identity_v = torch.eye(d_v, device=cov_v.device)
        identity_t = torch.eye(d_t, device=cov_t.device)

        # Correct metrics as specified
        # 1. Frobenius error (dimension-normalized)
        fro_error_v = torch.linalg.norm(cov_v - identity_v, 'fro') / torch.linalg.norm(identity_v, 'fro')
        fro_error_t = torch.linalg.norm(cov_t - identity_t, 'fro') / torch.linalg.norm(identity_t, 'fro')

        # 2. Off-diagonal mean absolute value
        off_diag_v = (cov_v - torch.diag(torch.diag(cov_v))).abs().mean()
        off_diag_t = (cov_t - torch.diag(torch.diag(cov_t))).abs().mean()

        # 3. Eigenvalue standard deviation (should be near 0 for identity)
        eigvals_v = torch.linalg.eigvalsh(cov_v)
        eigvals_t = torch.linalg.eigvalsh(cov_t)
        eigvar_std_v = torch.std(eigvals_v)
        eigvar_std_t = torch.std(eigvals_t)

        logger.info(f"Whitening quality metrics:")
        logger.info(f"  Vision - Fro error: {fro_error_v:.6f}, Off-diag: {off_diag_v:.6f}, Eigvar std: {eigvar_std_v:.6f}")
        logger.info(f"  Text   - Fro error: {fro_error_t:.6f}, Off-diag: {off_diag_t:.6f}, Eigvar std: {eigvar_std_t:.6f}")

        # Acceptance thresholds (looser for dev subset)
        fro_threshold = 0.10  # Looser for small sample
        off_threshold = 0.05
        eigvar_threshold = 0.10

        # Check quality
        vision_ok = fro_error_v < fro_threshold and off_diag_v < off_threshold and eigvar_std_v < eigvar_threshold
        text_ok = fro_error_t < fro_threshold and off_diag_t < off_threshold and eigvar_std_t < eigvar_threshold

        if not vision_ok:
            logger.warning(f"Vision whitening quality poor: fro={fro_error_v:.4f}, off={off_diag_v:.4f}, eigvar={eigvar_std_v:.4f}")
        if not text_ok:
            logger.warning(f"Text whitening quality poor: fro={fro_error_t:.4f}, off={off_diag_t:.4f}, eigvar={eigvar_std_t:.4f}")

        if vision_ok and text_ok:
            logger.info("✓ Whitening quality acceptable")

        # Round-trip coloring check
        features_v_recon, features_t_recon = self.inverse_transform(whitened_v, whitened_t)

        rtol_v = torch.linalg.norm(features_v_recon - features_v, 'fro') / torch.linalg.norm(features_v, 'fro')
        rtol_t = torch.linalg.norm(features_t_recon - features_t, 'fro') / torch.linalg.norm(features_t, 'fro')

        logger.info(f"Round-trip error - Vision: {rtol_v:.8f}, Text: {rtol_t:.8f}")

        if rtol_v > 1e-6 or rtol_t > 1e-6:
            logger.warning(f"Round-trip error too high - Vision: {rtol_v:.8f}, Text: {rtol_t:.8f}")
        else:
            logger.info("✓ Round-trip coloring check passed")

        return {
            'vision': {'fro_error': fro_error_v.item(), 'off_diag': off_diag_v.item(), 'eigvar_std': eigvar_std_v.item(), 'rtol': rtol_v.item()},
            'text': {'fro_error': fro_error_t.item(), 'off_diag': off_diag_t.item(), 'eigvar_std': eigvar_std_t.item(), 'rtol': rtol_t.item()}
        }

    def get_whitening_matrices(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get whitening matrices"""
        if not self.fitted:
            raise WhiteningError("Whitening transform not fitted")
        return self.W_v, self.W_t

    def save_state(self, filepath: str):
        """Save whitening transform state"""
        if not self.fitted:
            raise WhiteningError("Whitening transform not fitted")

        state = {
            'W_v': self.W_v,
            'W_t': self.W_t,
            'mean_v': self.mean_v,
            'mean_t': self.mean_t,
            'std_v': self.std_v,
            'std_t': self.std_t,
            'pca_v': self.pca_v,
            'pca_t': self.pca_t,
            'regularization': self.regularization,
            'use_correlation': self.use_correlation,
            'pca_dim': self.pca_dim,
            'fitted': self.fitted
        }
        torch.save(state, filepath)
        logger.info(f"Whitening transform saved to {filepath}")

    def load_state(self, filepath: str):
        """Load whitening transform state"""
        state = torch.load(filepath, map_location='cpu', weights_only=False)

        self.W_v = state['W_v']
        self.W_t = state['W_t']
        self.mean_v = state['mean_v']
        self.mean_t = state['mean_t']
        self.std_v = state.get('std_v', None)
        self.std_t = state.get('std_t', None)
        self.pca_v = state.get('pca_v', None)
        self.pca_t = state.get('pca_t', None)
        self.regularization = state['regularization']
        self.use_correlation = state.get('use_correlation', False)
        self.pca_dim = state.get('pca_dim', None)
        self.fitted = state['fitted']

        logger.info(f"Whitening transform loaded from {filepath}")