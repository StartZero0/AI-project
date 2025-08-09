"""
Stage 1: Whitened Joint Sparse Concept Discovery
"""

import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .whitening import WhiteningTransform
from .sparse_coding import JointSparseCoding
from .optimizers import StochasticBlockCoordinateDescent
from ..utils.exceptions import ConvergenceError

logger = logging.getLogger(__name__)

class ConceptDiscoveryTrainer:
    """Stage 1 trainer for concept discovery"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

        # Initialize components
        self.whitening = None
        self.model = None
        self.optimizer = None
        self.sigma_vt_w = None  # Fixed cross-covariance for CCA

        # Training state
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.patience_counter = 0

        logger.info("ConceptDiscoveryTrainer initialized")

    def setup(self, vision_features: torch.Tensor, text_features: torch.Tensor):
        """Setup whitening and model with feature dimensions"""
        logger.info("Setting up Stage 1 components...")

        # Get feature dimensions
        d_v, d_t = vision_features.shape[1], text_features.shape[1]
        logger.info(f"Feature dimensions: vision={d_v}, text={d_t}")

        # Initialize whitening transform with PCA reduction for p>>n stability
        pca_dim = 64 if d_v > 200 else None  # Use PCA if high-dimensional
        self.whitening = WhiteningTransform(
            regularization=self.config.whitening_regularization,
            use_correlation=True,  # Use ZCA-cor for better stability
            pca_dim=pca_dim  # Reduce to 64D for numerical stability in p>>n regime
        )
        self.whitening.fit(vision_features, text_features)

        # Compute whitened features and cross-covariance
        whitened_v, whitened_t = self.whitening.transform(vision_features, text_features)

        # Apply PCA dimensionality reduction for numerical stability (p >> n case)
        if d_v > 64:  # Only apply PCA if dimensions are large
            logger.info("Applying PCA dimensionality reduction for numerical stability...")
            from ..utils.mps_safelinalg import safe_pca_projection

            # Reduce to 64 dimensions for stable Procrustes
            whitened_v_pca, self.pca_vision_proj = safe_pca_projection(whitened_v, n_components=64)
            whitened_t_pca, self.pca_text_proj = safe_pca_projection(whitened_t, n_components=64)

            logger.info(f"PCA reduction: {d_v}D → {whitened_v_pca.shape[1]}D")

            # Update dimensions and use PCA features
            d_v_pca, d_t_pca = whitened_v_pca.shape[1], whitened_t_pca.shape[1]
            whitened_v, whitened_t = whitened_v_pca, whitened_t_pca
        else:
            d_v_pca, d_t_pca = d_v, d_t

        # PCA reduction already applied above if needed

        # Compute cross-covariance with shrinkage regularization
        from ..utils.mps_safelinalg import shrink_cov

        # Use shrinkage on cross-covariance for numerical stability
        Cv = shrink_cov(whitened_v, lam=1e-2)
        Ct = shrink_cov(whitened_t, lam=1e-2)

        # Cross-covariance between vision and text
        cross_cov = (whitened_v.T @ whitened_t) / max(1, whitened_v.size(0) - 1)
        # Apply light shrinkage to cross-covariance
        eye_cross = torch.eye(min(cross_cov.shape), device=cross_cov.device, dtype=cross_cov.dtype)
        if cross_cov.shape[0] == cross_cov.shape[1]:
            self.sigma_vt_w = cross_cov * 0.99 + 0.01 * eye_cross
        else:
            self.sigma_vt_w = cross_cov

        logger.info(f"Cross-covariance computed with shrinkage: {self.sigma_vt_w.shape}")

        # Initialize joint sparse coding model with potentially reduced dimensions
        self.model = JointSparseCoding(
            d_v=d_v_pca,
            d_t=d_t_pca,
            k=self.config.num_concepts,
            k_res=self.config.num_residual_concepts
        ).to(self.device)

        # Initialize optimizer
        self.optimizer = StochasticBlockCoordinateDescent(
            self.model,
            lr_u=self.config.learning_rate * 10,  # Higher LR for activations
            lr_c=self.config.learning_rate
        )

        logger.info("Stage 1 setup completed")

    def train_epoch(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> Dict[str, float]:
        """Train one epoch"""
        self.model.train()

        # Apply whitening
        h_v, h_t = self.whitening.transform(vision_features, text_features)
        h_v, h_t = h_v.to(self.device), h_t.to(self.device)

        # Apply PCA reduction if available (from setup)
        if hasattr(self, 'pca_vision_proj'):
            # Ensure PCA projection matrices are on the same device
            pca_v_proj = self.pca_vision_proj.to(h_v.device)
            pca_t_proj = self.pca_text_proj.to(h_t.device)
            h_v = h_v @ pca_v_proj
            h_t = h_t @ pca_t_proj

        N = h_v.shape[0]

        # Initialize activations
        U = torch.randn(N, self.config.num_concepts, device=self.device) * 0.1
        U_v = torch.randn(N, self.config.num_residual_concepts, device=self.device) * 0.1
        U_t = torch.randn(N, self.config.num_residual_concepts, device=self.device) * 0.1

        # Hyperparameters
        hyperparams = {
            'lambda_l1': self.config.lambda_l1,
            'lambda_residual': self.config.lambda_residual,
            'lambda_cca': self.config.lambda_cca,
            'lambda_orthogonality': self.config.lambda_orthogonality,
            'lambda_procrustes': self.config.lambda_procrustes,
            'lambda_jacobian': self.config.lambda_jacobian
        }

        epoch_losses = []

        # S-BCD iterations
        num_iterations = max(1, N // self.config.batch_size)

        for iteration in range(num_iterations):
            # Step 1: Update U (activations) using FISTA
            U, U_v, U_t = self.optimizer.step_u_subproblem(
                h_v, h_t, U, U_v, U_t,
                hyperparams['lambda_l1'],
                hyperparams['lambda_residual']
            )

            # Step 2: Update C (concept dictionaries) using manifold optimization
            losses = self.optimizer.step_c_subproblem(
                h_v, h_t, U, U_v, U_t,
                self.sigma_vt_w.to(self.device),
                hyperparams
            )

            epoch_losses.append({k: v.item() for k, v in losses.items()})

        # Update Procrustes matrix
        self.optimizer.update_procrustes()

        # Compute average losses
        avg_losses = {}
        for key in epoch_losses[0].keys():
            avg_losses[key] = np.mean([loss[key] for loss in epoch_losses])

        return avg_losses

    def validate(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()

        with torch.no_grad():
            # Apply whitening
            h_v, h_t = self.whitening.transform(vision_features, text_features)
            h_v, h_t = h_v.to(self.device), h_t.to(self.device)

            # Apply PCA reduction if available (from training)
            if hasattr(self, 'pca_vision_proj'):
                # Ensure PCA projection matrices are on the same device
                pca_v_proj = self.pca_vision_proj.to(h_v.device)
                pca_t_proj = self.pca_text_proj.to(h_t.device)
                h_v = h_v @ pca_v_proj
                h_t = h_t @ pca_t_proj

            N = h_v.shape[0]

            # Initialize activations and run FISTA to get sparse codes
            U = torch.randn(N, self.config.num_concepts, device=self.device) * 0.1
            U_v = torch.randn(N, self.config.num_residual_concepts, device=self.device) * 0.1
            U_t = torch.randn(N, self.config.num_residual_concepts, device=self.device) * 0.1

            # Run a few FISTA steps to get sparse activations for validation
            U, U_v, U_t = self.optimizer.step_u_subproblem(
                h_v, h_t, U, U_v, U_t,
                self.config.lambda_l1,
                self.config.lambda_residual
            )

            # Forward pass
            outputs = self.model(h_v, h_t, U, U_v, U_t)

            # Compute losses (disable Jacobian penalty during validation)
            hyperparams = {
                'lambda_l1': self.config.lambda_l1,
                'lambda_residual': self.config.lambda_residual,
                'lambda_cca': self.config.lambda_cca,
                'lambda_orthogonality': self.config.lambda_orthogonality,
                'lambda_procrustes': self.config.lambda_procrustes,
                'lambda_jacobian': 0.0  # Disable during validation
            }

            losses = self.model.compute_loss(
                outputs, h_v, h_t, U, U_v, U_t,
                self.sigma_vt_w.to(self.device),
                hyperparams
            )

            # Compute additional metrics
            C_v_orth, C_t_orth = self.model.get_concept_dictionaries()

            # Orthogonality quality
            orth_error_v = torch.norm(C_v_orth.T @ C_v_orth - torch.eye(self.config.num_concepts).to(self.device)).item()
            orth_error_t = torch.norm(C_t_orth.T @ C_t_orth - torch.eye(self.config.num_concepts).to(self.device)).item()

            # Sparsity statistics (count near-zeros)
            sparsity_ratio = (U.abs() < 1e-6).float().mean().item()

            val_metrics = {k: v.item() for k, v in losses.items()}
            val_metrics.update({
                'orth_error_v': orth_error_v,
                'orth_error_t': orth_error_t,
                'sparsity_ratio': sparsity_ratio
            })

            return val_metrics

    def train(self, train_vision_features: torch.Tensor, train_text_features: torch.Tensor,
              val_vision_features: Optional[torch.Tensor] = None,
              val_text_features: Optional[torch.Tensor] = None) -> Dict[str, list]:
        """Full training loop"""
        logger.info("Starting Stage 1 training...")

        # Setup if not already done
        if self.model is None:
            self.setup(train_vision_features, train_text_features)

        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'orth_error': [],
            'sparsity_ratio': []
        }

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch

            # Training
            train_losses = self.train_epoch(train_vision_features, train_text_features)

            # Validation
            if val_vision_features is not None and val_text_features is not None:
                val_metrics = self.validate(val_vision_features, val_text_features)
            else:
                val_metrics = self.validate(train_vision_features, train_text_features)

            # Log progress
            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}")
            logger.info(f"  Train Loss: {train_losses['total_loss']:.6f}")
            logger.info(f"  Val Loss: {val_metrics['total_loss']:.6f}")
            logger.info(f"  Orthogonality Error: {val_metrics['orth_error_v']:.6f}")
            logger.info(f"  Sparsity Ratio: {val_metrics['sparsity_ratio']:.4f}")

            # Update history
            history['train_loss'].append(train_losses['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['orth_error'].append(val_metrics['orth_error_v'])
            history['sparsity_ratio'].append(val_metrics['sparsity_ratio'])

            # Early stopping
            if val_metrics['total_loss'] < self.best_loss:
                self.best_loss = val_metrics['total_loss']
                self.patience_counter = 0
                self.save_checkpoint('best_model.pt')
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        logger.info("Stage 1 training completed")
        return history

    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'whitening_state': {
                'W_v': self.whitening.W_v,
                'W_t': self.whitening.W_t,
                'mean_v': self.whitening.mean_v,
                'mean_t': self.whitening.mean_t,
                'fitted': self.whitening.fitted
            },
            'sigma_vt_w': self.sigma_vt_w,
            'config': self.config,
            'epoch': self.current_epoch,
            'best_loss': self.best_loss
        }

        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # Restore model
        if self.model is None:
            d_v = checkpoint['whitening_state']['W_v'].shape[0]
            d_t = checkpoint['whitening_state']['W_t'].shape[0]
            self.model = JointSparseCoding(
                d_v=d_v, d_t=d_t,
                k=self.config.num_concepts,
                k_res=self.config.num_residual_concepts
            ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        # Restore whitening
        if self.whitening is None:
            self.whitening = WhiteningTransform()

        self.whitening.W_v = checkpoint['whitening_state']['W_v']
        self.whitening.W_t = checkpoint['whitening_state']['W_t']
        self.whitening.mean_v = checkpoint['whitening_state']['mean_v']
        self.whitening.mean_t = checkpoint['whitening_state']['mean_t']
        self.whitening.fitted = checkpoint['whitening_state']['fitted']

        # Restore other state
        self.sigma_vt_w = checkpoint['sigma_vt_w']
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']

        logger.info(f"Checkpoint loaded from {filepath}")

    def get_learned_concepts(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get learned concept dictionaries in original space"""
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Get orthogonalized concepts in whitened space
        C_v_whitened, C_t_whitened = self.model.get_concept_dictionaries()

        # Transform back to original space (de-whitening)
        W_v_inv = torch.linalg.pinv(self.whitening.W_v)
        W_t_inv = torch.linalg.pinv(self.whitening.W_t)

        C_v_original = W_v_inv @ C_v_whitened
        C_t_original = W_t_inv @ C_t_whitened

        return C_v_original, C_t_original