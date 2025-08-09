"""
Concept Token Projector for Stage 3 Generative Modeling.

Projects concept indices and weights to token embeddings for SD-2.1 UNet (1024-d)
and GPT-2 prefix tuning (768-d).
"""

import logging
from typing import Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class ConceptTokenProjector(nn.Module):
    """
    Projects concept indices and weights to token embeddings for generative models.

    Supports both SD-2.1 UNet cross-attention (1024-d) and GPT-2 prefix tuning (768-d).
    Maintains separate token banks for main concepts and residuals.
    """

    def __init__(self, k_main: int = 1024, k_res: int = 64,
                 d_sd: int = 1024, d_gpt: int = 768):
        super().__init__()

        self.k_main = k_main
        self.k_res = k_res
        self.d_sd = d_sd
        self.d_gpt = d_gpt

        # Concept token banks (learned embeddings)
        # SD-2.1 UNet path (1024-d for OpenCLIP compatibility)
        self.W_emb_sd = nn.Parameter(torch.randn(k_main, d_sd) * 0.02)   # Main concepts
        self.W_res_sd = nn.Parameter(torch.randn(k_res, d_sd) * 0.02)    # Residual concepts

        # GPT-2 prefix path (768-d)
        self.W_emb_gpt = nn.Parameter(torch.randn(k_main, d_gpt) * 0.02) # Main concepts
        self.W_res_gpt = nn.Parameter(torch.randn(k_res, d_gpt) * 0.02)  # Residual concepts

        # Learnable scaling for gate weights
        self.tanh_kappa = nn.Parameter(torch.tensor(1.0))

        logger.info(f"ConceptTokenProjector initialized: k_main={k_main}, k_res={k_res}, d_sd={d_sd}, d_gpt={d_gpt}")

    def make_tokens(self, idx: torch.Tensor, w: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """
        Create weighted concept tokens from indices and weights.

        Args:
            idx: Concept indices [B, M]
            w: Concept weights [B, M]
            bank: Token embedding bank [K, D]

        Returns:
            tokens: Weighted concept tokens [B, M, D]
        """
        B, M = idx.shape

        # Gather tokens from bank
        tokens = bank[idx]  # [B, M, D]

        # Apply tanh-scaled weights
        weights = torch.tanh(self.tanh_kappa * w).unsqueeze(-1)  # [B, M, 1]
        weighted_tokens = tokens * weights  # [B, M, D]

        return weighted_tokens

    def forward(self, idx_main: torch.Tensor, w_main: torch.Tensor,
                idx_res: torch.Tensor, w_res: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor],
                                                                      Tuple[torch.Tensor, torch.Tensor]]:
        """
        Project concept indices and weights to token embeddings.

        Args:
            idx_main: Main concept indices [B, M]
            w_main: Main concept weights [B, M]
            idx_res: Residual concept indices [B, R]
            w_res: Residual concept weights [B, R]

        Returns:
            sd_tokens: (main_tokens_sd, res_tokens_sd) for UNet cross-attention
            gpt_tokens: (main_tokens_gpt, res_tokens_gpt) for GPT-2 prefix
        """
        # SD-2.1 UNet branch (1024-d)
        Tm_sd = self.make_tokens(idx_main, w_main, self.W_emb_sd)  # [B, M, 1024]
        Tr_sd = self.make_tokens(idx_res, w_res, self.W_res_sd)    # [B, R, 1024]

        # GPT-2 branch (768-d)
        Tm_gpt = self.make_tokens(idx_main, w_main, self.W_emb_gpt)  # [B, M, 768]
        Tr_gpt = self.make_tokens(idx_res, w_res, self.W_res_gpt)    # [B, R, 768]

        return (Tm_sd, Tr_sd), (Tm_gpt, Tr_gpt)

    def get_sd_tokens(self, idx_main: torch.Tensor, w_main: torch.Tensor,
                      idx_res: torch.Tensor, w_res: torch.Tensor) -> torch.Tensor:
        """Get concatenated SD tokens for UNet cross-attention"""
        (Tm_sd, Tr_sd), _ = self.forward(idx_main, w_main, idx_res, w_res)
        return torch.cat([Tm_sd, Tr_sd], dim=1)  # [B, M+R, 1024]

    def get_gpt_tokens(self, idx_main: torch.Tensor, w_main: torch.Tensor,
                       idx_res: torch.Tensor, w_res: torch.Tensor) -> torch.Tensor:
        """Get concatenated GPT tokens for prefix tuning"""
        _, (Tm_gpt, Tr_gpt) = self.forward(idx_main, w_main, idx_res, w_res)
        return torch.cat([Tm_gpt, Tr_gpt], dim=1)  # [B, M+R, 768]

def orth_residual_penalty(W_emb: torch.Tensor, W_res: torch.Tensor) -> torch.Tensor:
    """
    Orthogonality penalty to keep main and residual concept spaces distinct.

    Args:
        W_emb: Main concept embeddings [K_main, D]
        W_res: Residual concept embeddings [K_res, D]

    Returns:
        penalty: Scalar orthogonality penalty
    """
    # Encourage W_emb @ W_res^T ≈ 0 (cross-correlation between concept spaces)
    cross_product = W_emb @ W_res.T  # [K_main, K_res]
    penalty = cross_product.pow(2).mean()

    return penalty

class ConceptTokenStats:
    """Utility class for tracking concept token statistics"""

    @staticmethod
    def compute_token_norms(tokens: torch.Tensor) -> Dict[str, float]:
        """Compute token embedding norms"""
        norms = tokens.norm(dim=-1)  # [B, M]
        return {
            'mean_norm': norms.mean().item(),
            'std_norm': norms.std().item(),
            'min_norm': norms.min().item(),
            'max_norm': norms.max().item()
        }

    @staticmethod
    def compute_attention_mass(attention_weights: torch.Tensor,
                              concept_start_idx: int, concept_end_idx: int) -> float:
        """
        Compute attention mass on concept tokens.

        Args:
            attention_weights: [B, H, N_q, N_k] attention weights
            concept_start_idx: Start index of concept tokens in sequence
            concept_end_idx: End index of concept tokens in sequence

        Returns:
            mass: Fraction of attention mass on concept tokens
        """
        concept_mass = attention_weights[:, :, :, concept_start_idx:concept_end_idx].sum()
        total_mass = attention_weights.sum()

        return (concept_mass / total_mass).item()

    @staticmethod
    def validate_token_shapes(sd_tokens: torch.Tensor, gpt_tokens: torch.Tensor,
                             expected_sd_dim: int = 1024, expected_gpt_dim: int = 768):
        """Validate token embedding shapes"""
        assert sd_tokens.shape[-1] == expected_sd_dim, f"SD tokens wrong dim: {sd_tokens.shape[-1]} != {expected_sd_dim}"
        assert gpt_tokens.shape[-1] == expected_gpt_dim, f"GPT tokens wrong dim: {gpt_tokens.shape[-1]} != {expected_gpt_dim}"
        assert sd_tokens.shape[:-1] == gpt_tokens.shape[:-1], f"Token sequence shapes mismatch: {sd_tokens.shape[:-1]} != {gpt_tokens.shape[:-1]}"

        logger.debug(f"Token shapes validated: SD={sd_tokens.shape}, GPT={gpt_tokens.shape}")