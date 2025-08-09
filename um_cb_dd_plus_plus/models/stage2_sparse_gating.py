"""
Stage 2: Input-Dependent Global Sparse Gating

Implements GateNet that maps whitened CLIP features to sparse concept distributions
using differentiable Top-K selection with straight-through estimators.
"""

import logging
from typing import Dict, Tuple, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .gumbel_topk import GumbelTopKWithoutReplacement
from .global_sparsity import GlobalSparsityRegularizer
from ..utils.exceptions import ConvergenceError

logger = logging.getLogger(__name__)

class GateNet(nn.Module):
    """
    Input-dependent gating network that maps whitened features to sparse concept distributions.

    Args:
        d: Input feature dimension (768 for CLIP)
        k: Number of main concepts (1024 default, 32 for dev)
        k_res: Number of residual concepts (64 default, 8 for dev)
        hidden: Hidden layer dimension
        dropout: Dropout rate
    """

    def __init__(self, d: int = 768, k: int = 1024, k_res: int = 64,
                 hidden: int = 1024, dropout: float = 0.1):
        super().__init__()

        self.d = d
        self.k = k
        self.k_res = k_res

        # Backbone: processes concatenated whitened vision + text features
        self.backbone = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU()
        )

        # Heads for main concepts and residuals
        self.head_main = nn.Linear(hidden, k)      # logits for main concepts
        self.head_res = nn.Linear(hidden, k_res)   # logits for residuals

        # Initialize weights
        self._init_weights()

        logger.info(f"GateNet initialized: d={d}, k={k}, k_res={k_res}, hidden={hidden}")

    def _init_weights(self):
        """Initialize weights with proper scaling"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, v_w: torch.Tensor, t_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through gating network.

        Args:
            v_w: Whitened vision features [B, d]
            t_w: Whitened text features [B, d]

        Returns:
            logits_main: Main concept logits [B, k]
            logits_res: Residual concept logits [B, k_res]
        """
        # Concatenate whitened features
        h_input = torch.cat([v_w, t_w], dim=-1)  # [B, 2*d]

        # Process through backbone
        h = self.backbone(h_input)  # [B, hidden]

        # Generate logits
        logits_main = self.head_main(h)  # [B, k]
        logits_res = self.head_res(h)    # [B, k_res]

        return logits_main, logits_res

class ConceptDropout(nn.Module):
    """
    Concept-level dropout to prevent co-adaptation.
    Randomly zeros out concepts before Top-K selection.
    """

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply concept dropout during training"""
        if not self.training:
            return logits

        # Create dropout mask
        mask = torch.rand_like(logits) > self.p
        return logits * mask.float()

def match_to(module, *tensors):
    """Force tensors to match module's device and dtype"""
    dev = next(module.parameters()).device
    dt = next(module.parameters()).dtype
    return [t.to(dev, dtype=dt) for t in tensors]


def concept_token_adapter(gatenet: GateNet, v_w: torch.Tensor, t_w: torch.Tensor,
                         top_m: int = 32, kappa: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Inference adapter for Stage 3 consumption with device matching.

    Args:
        gatenet: Trained gating network
        v_w: Whitened vision features [B, d]
        t_w: Whitened text features [B, d]
        top_m: Number of top concepts to select
        kappa: Scaling factor for weights

    Returns:
        idx: Selected concept indices [B, M]
        weights: Concept weights [B, M]
    """
    gatenet.eval()

    with torch.no_grad():
        # Force inputs to match gatenet device/dtype
        v_w, t_w = match_to(gatenet, v_w, t_w)

        logits_main, logits_res = gatenet(v_w, t_w)

        # Hard Top-M selection (no Gumbel noise at inference)
        top_values, idx = logits_main.topk(top_m, dim=-1)  # [B, M]

        # Compute weights using tanh scaling
        weights = torch.tanh(kappa * top_values)  # [B, M]

    return idx, weights

class SparseGatingTrainer:
    """
    Stage 2 trainer for input-dependent sparse gating.
    """

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

        # Initialize components
        self.gatenet = None
        self.gumbel_topk = None
        self.global_regularizer = None
        self.local_sparsity = None
        self.concept_dropout = None
        self.temperature_scheduler = None

        # Training state
        self.current_epoch = 0
        self.current_step = 0
        self.best_loss = float('inf')
        self.patience_counter = 0

        logger.info("SparseGatingTrainer initialized")

    def setup(self, feature_dim: int):
        """Setup all Stage 2 components"""
        logger.info("Setting up Stage 2 components...")

        # Initialize GateNet
        self.gatenet = GateNet(
            d=feature_dim,
            k=self.config.num_concepts,
            k_res=self.config.num_residual_concepts,
            hidden=1024,
            dropout=0.1
        ).to(self.device)

        # Initialize Gumbel-Top-K
        self.gumbel_topk = GumbelTopKWithoutReplacement(straight_through=True)

        # Initialize regularizers
        self.global_regularizer = GlobalSparsityRegularizer(
            k=self.config.num_concepts,
            ema_decay=self.config.ema_decay,
            l1=self.config.lambda_elastic_l1,
            l2=self.config.lambda_elastic_l2,
            min_rate=self.config.min_activation_target
        ).to(self.device)

        from .global_sparsity import LocalSparsityLoss, TemperatureScheduler

        self.local_sparsity = LocalSparsityLoss(lambda_local=1e-3)
        self.concept_dropout = ConceptDropout(p=self.config.concept_dropout_rate)

        # Temperature scheduler
        total_steps = self.config.num_epochs * 100  # Estimate
        self.temperature_scheduler = TemperatureScheduler(
            tau_max=self.config.gumbel_temperature_start,
            tau_min=self.config.gumbel_temperature_end,
            total_steps=total_steps
        )

        logger.info("Stage 2 setup completed")

    def train_epoch(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> Dict[str, float]:
        """Train one epoch"""
        self.gatenet.train()

        # Move features to device
        v_w = vision_features.to(self.device)
        t_w = text_features.to(self.device)

        # Forward pass
        logits_main, logits_res = self.gatenet(v_w, t_w)

        # Apply concept dropout during training
        logits_main_dropped = self.concept_dropout(logits_main)

        # Get current temperature
        tau = self.temperature_scheduler.get_temperature(self.current_step)

        # Differentiable Top-K selection
        k_cap = self.config.top_k_concepts
        soft_one_hot, hard_indices = self.gumbel_topk(logits_main_dropped, k_cap, tau)

        # Compute probabilities for regularization
        probs = torch.sigmoid(logits_main)  # [B, k]

        # Compute losses
        local_loss = self.local_sparsity(probs)
        global_loss = self.global_regularizer(probs)

        total_loss = local_loss + global_loss

        # Update step counter
        self.current_step += 1

        # Compute metrics
        effective_k = self._compute_effective_sparsity(soft_one_hot)
        vocab_size = self.global_regularizer.get_vocabulary_size()

        return {
            'total_loss': total_loss.item(),
            'local_loss': local_loss.item(),
            'global_loss': global_loss.item(),
            'temperature': tau,
            'effective_k_mean': effective_k.mean().item(),
            'effective_k_std': effective_k.std().item(),
            'vocab_size': vocab_size
        }

    def validate(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> Dict[str, float]:
        """Validate model"""
        self.gatenet.eval()

        with torch.no_grad():
            # Move features to device
            v_w = vision_features.to(self.device)
            t_w = text_features.to(self.device)

            # Forward pass (no dropout during validation)
            logits_main, logits_res = self.gatenet(v_w, t_w)

            # Use current temperature for validation
            tau = self.temperature_scheduler.get_temperature(self.current_step)

            # Top-K selection
            k_cap = self.config.top_k_concepts
            soft_one_hot, hard_indices = self.gumbel_topk(logits_main, k_cap, tau)

            # Compute probabilities
            probs = torch.sigmoid(logits_main)

            # Compute losses
            local_loss = self.local_sparsity(probs)
            global_loss = self.global_regularizer(probs)
            total_loss = local_loss + global_loss

            # Compute metrics
            effective_k = self._compute_effective_sparsity(soft_one_hot)
            vocab_size = self.global_regularizer.get_vocabulary_size()

            # Additional validation metrics
            global_stats = self.global_regularizer.get_statistics()

            val_metrics = {
                'total_loss': total_loss.item(),
                'local_loss': local_loss.item(),
                'global_loss': global_loss.item(),
                'temperature': tau,
                'effective_k_mean': effective_k.mean().item(),
                'effective_k_std': effective_k.std().item(),
                'vocab_size': vocab_size,
                **global_stats
            }

            return val_metrics

    def _compute_effective_sparsity(self, soft_one_hot: torch.Tensor) -> torch.Tensor:
        """Compute effective number of active concepts per sample"""
        # Sum over K dimension to get per-concept weights
        concept_weights = soft_one_hot.sum(dim=1)  # [B, C]
        effective_k = (concept_weights > 1e-6).float().sum(dim=1)  # [B]
        return effective_k

    def train(self, train_vision_features: torch.Tensor, train_text_features: torch.Tensor,
              val_vision_features: Optional[torch.Tensor] = None,
              val_text_features: Optional[torch.Tensor] = None) -> Dict[str, list]:
        """Full training loop"""
        logger.info("Starting Stage 2 training...")

        # Setup if not already done
        if self.gatenet is None:
            feature_dim = train_vision_features.shape[1]
            self.setup(feature_dim)

        # Initialize optimizer
        optimizer = torch.optim.AdamW(
            self.gatenet.parameters(),
            lr=self.config.learning_rate,
            weight_decay=1e-2
        )

        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'effective_k': [],
            'vocab_size': [],
            'temperature': []
        }

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch

            # Training
            optimizer.zero_grad()

            # Forward pass
            v_w = train_vision_features.to(self.device)
            t_w = train_text_features.to(self.device)

            logits_main, logits_res = self.gatenet(v_w, t_w)
            logits_main_dropped = self.concept_dropout(logits_main)

            # Get current temperature
            tau = self.temperature_scheduler.get_temperature(self.current_step)

            # Differentiable Top-K selection
            k_cap = self.config.top_k_concepts
            soft_one_hot, hard_indices = self.gumbel_topk(logits_main_dropped, k_cap, tau)

            # Compute probabilities for regularization
            probs = torch.sigmoid(logits_main)

            # Compute losses
            local_loss = self.local_sparsity(probs)
            global_loss = self.global_regularizer(probs)
            total_loss = local_loss + global_loss

            # Backward pass
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.gatenet.parameters(), self.config.gradient_clip_norm)

            optimizer.step()

            # Update step counter
            self.current_step += 1

            # Compute metrics
            effective_k = self._compute_effective_sparsity(soft_one_hot)
            vocab_size = self.global_regularizer.get_vocabulary_size()

            train_metrics = {
                'total_loss': total_loss.item(),
                'local_loss': local_loss.item(),
                'global_loss': global_loss.item(),
                'temperature': tau,
                'effective_k_mean': effective_k.mean().item(),
                'effective_k_std': effective_k.std().item(),
                'vocab_size': vocab_size
            }

            # Validation
            if val_vision_features is not None and val_text_features is not None:
                val_metrics = self.validate(val_vision_features, val_text_features)
            else:
                val_metrics = self.validate(train_vision_features, train_text_features)

            # Log progress
            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}")
            logger.info(f"  Train Loss: {train_metrics['total_loss']:.6f}")
            logger.info(f"  Val Loss: {val_metrics['total_loss']:.6f}")
            logger.info(f"  Effective K: {val_metrics['effective_k_mean']:.2f} ± {val_metrics['effective_k_std']:.2f}")
            logger.info(f"  Vocab Size: {val_metrics['vocab_size']}")
            logger.info(f"  Temperature: {val_metrics['temperature']:.4f}")

            # Update history
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['effective_k'].append(val_metrics['effective_k_mean'])
            history['vocab_size'].append(val_metrics['vocab_size'])
            history['temperature'].append(val_metrics['temperature'])

            # Early stopping based on vocabulary size stabilization
            if len(history['vocab_size']) >= 3:
                recent_vocab_sizes = history['vocab_size'][-3:]
                vocab_std = torch.tensor(recent_vocab_sizes, dtype=torch.float32).std().item()
                if vocab_std < 2.0:  # Vocabulary size stabilized
                    self.patience_counter += 1
                else:
                    self.patience_counter = 0

                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1} (vocabulary stabilized)")
                    break

            # Save checkpoint
            if (epoch + 1) % self.config.checkpoint_every == 0:
                self.save_checkpoint(f'stage2_epoch_{epoch+1}.pt')

        logger.info("Stage 2 training completed")
        return history

    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'gatenet_state_dict': self.gatenet.state_dict(),
            'global_regularizer_state_dict': self.global_regularizer.state_dict(),
            'config': self.config,
            'epoch': self.current_epoch,
            'step': self.current_step,
            'best_loss': self.best_loss
        }

        torch.save(checkpoint, filepath)
        logger.info(f"Stage 2 checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # Restore model
        if self.gatenet is None:
            feature_dim = 768  # Default CLIP dimension
            self.setup(feature_dim)

        self.gatenet.load_state_dict(checkpoint['gatenet_state_dict'])
        self.global_regularizer.load_state_dict(checkpoint['global_regularizer_state_dict'])

        # Restore training state
        self.current_epoch = checkpoint['epoch']
        self.current_step = checkpoint['step']
        self.best_loss = checkpoint['best_loss']

        logger.info(f"Stage 2 checkpoint loaded from {filepath}")