"""
Robust PCA with randomized SVD for p >> n numerical stability.

Reduces dimension (e.g., 768→64) on CPU with randomized SVD, then projects to MPS 
for training. This slashes condition numbers and stops the SVD "error code 11" cascade.
"""

import torch
import logging

logger = logging.getLogger(__name__)


@torch.no_grad()
def safe_pca_projection(X: torch.Tensor, n_components: int = 64) -> torch.Tensor:
    """
    Robust PCA projection using randomized SVD for p >> n stability.
    
    Your 200×768 CLIP features are p≫n; reduce dimension once (e.g., 768→64) 
    on CPU with randomized SVD, then project to MPS for training. This slashes 
    condition numbers and stops the SVD "error code 11" cascade.
    
    Args:
        X: Input features [n_samples, n_features]
        n_components: Target dimensionality (default: 64)
        
    Returns:
        Vk: Projection matrix [n_features, n_components] for X @ Vk -> [*, n_components]
        
    References:
        - Halko et al. (2011): Finding structure with randomness
        - Randomized SVD is expressly designed for robust low-rank approximations 
          in high-dimensional, ill-conditioned regimes
    """
    dev, dt = X.device, X.dtype
    n_samples, n_features = X.shape
    
    # Center the data and move to CPU/float64 for stability
    Xc = (X - X.mean(0, keepdim=True)).to("cpu", torch.float64)
    
    # Randomized range finder: Y = Xc @ Omega
    k = min(n_components, min(n_samples, n_features) - 1)
    Omega = torch.randn(Xc.size(1), 2*k, dtype=Xc.dtype)
    Y = Xc @ Omega
    
    # Power iterations for better approximation (optional)
    for _ in range(2):
        Y = Xc @ (Xc.T @ Y)
    
    # Orthonormal basis via CPU QR
    Q, _ = torch.linalg.qr(Y, mode='reduced')
    
    # Project and compute SVD in reduced space
    B = Q.T @ Xc
    Uhat, S, Vh = torch.linalg.svd(B, full_matrices=False)
    
    # Extract top k components
    Vk = (Vh[:k, :].T).contiguous()  # [n_features, k]
    
    # Move back to original device/dtype
    Vk = Vk.to(dev, dtype=dt)
    
    logger.info(f"PCA projection: {n_features}D → {k}D (explained variance ratio: {(S[:k]**2).sum() / (S**2).sum():.3f})")
    
    return Vk


@torch.no_grad()
def apply_pca_reduction(vision_features: torch.Tensor, text_features: torch.Tensor, 
                       n_components: int = 64) -> tuple:
    """
    Apply PCA reduction to both vision and text features.
    
    Args:
        vision_features: Vision features [n_samples, d_vision]
        text_features: Text features [n_samples, d_text]
        n_components: Target dimensionality
        
    Returns:
        Tuple of (reduced_vision, reduced_text, vision_proj, text_proj)
    """
    # Compute projection matrices
    proj_v = safe_pca_projection(vision_features, n_components)
    proj_t = safe_pca_projection(text_features, n_components)
    
    # Apply projections
    v_reduced = vision_features @ proj_v
    t_reduced = text_features @ proj_t
    
    logger.info(f"Applied PCA reduction: {vision_features.shape[1]}D → {v_reduced.shape[1]}D")
    
    return v_reduced, t_reduced, proj_v, proj_t
