"""
MPS-Safe Linear Algebra Operations

Provides CPU fallback for linear algebra operations not implemented on Apple MPS backend.
"""

import torch


def mps_safe_qr(A: torch.Tensor, mode: str = 'reduced', no_grad: bool = True) -> torch.Tensor:
    """
    Orthogonalize columns of A via QR. If A is on MPS, compute on CPU and
    return Q on the original device/dtype.

    Args:
        A: Input tensor to orthogonalize [m, n]
        mode: QR mode ('reduced' or 'complete')
        no_grad: Whether to detach from computation graph (default: True)

    Returns:
        Q: Orthogonal matrix with same device/dtype as input
    """
    dev, dtype = A.device, A.dtype

    def _qr_impl(tensor):
        if dev.type == 'mps':
            # MPS doesn't support QR decomposition - use CPU fallback
            if no_grad:
                tensor_cpu = tensor.detach().to('cpu', torch.float32, copy=True)
            else:
                tensor_cpu = tensor.to('cpu', torch.float32)
            Q, _ = torch.linalg.qr(tensor_cpu, mode=mode)
            return Q.to(dev, dtype=dtype, non_blocking=True)
        else:
            # Native device supports QR
            Q, _ = torch.linalg.qr(tensor, mode=mode)
            return Q

    if no_grad:
        with torch.no_grad():
            return _qr_impl(A)
    else:
        return _qr_impl(A)


@torch.no_grad()
def mps_safe_svd(A: torch.Tensor, full_matrices: bool = True, regularization: float = 1e-8) -> tuple:
    """
    SVD decomposition with MPS fallback and numerical stability.

    Args:
        A: Input tensor [m, n]
        full_matrices: Whether to compute full or reduced SVD
        regularization: Small value added to diagonal for numerical stability

    Returns:
        U, S, Vh: SVD components on original device/dtype
    """
    dev, dtype = A.device, A.dtype

    def _robust_svd(tensor):
        """Robust SVD with regularization for ill-conditioned matrices"""
        try:
            # First attempt: standard SVD
            return torch.linalg.svd(tensor, full_matrices=full_matrices)
        except torch._C._LinAlgError as e:
            if "failed to converge" in str(e) or "ill-conditioned" in str(e):
                # Add small regularization to diagonal
                m, n = tensor.shape
                if m >= n:
                    # Tall matrix: regularize A^T A
                    regularized = tensor.T @ tensor + regularization * torch.eye(n, device=tensor.device, dtype=tensor.dtype)
                    U_reg, S_reg, Vh_reg = torch.linalg.svd(regularized, full_matrices=False)
                    # Reconstruct original SVD from regularized version
                    S_orig = torch.sqrt(torch.clamp(S_reg - regularization, min=0))
                    U_orig = tensor @ Vh_reg.T @ torch.diag(1.0 / (S_orig + 1e-10))
                    return U_orig, S_orig, Vh_reg
                else:
                    # Wide matrix: regularize A A^T
                    regularized = tensor @ tensor.T + regularization * torch.eye(m, device=tensor.device, dtype=tensor.dtype)
                    U_reg, S_reg, Vh_reg = torch.linalg.svd(regularized, full_matrices=False)
                    # Reconstruct original SVD from regularized version
                    S_orig = torch.sqrt(torch.clamp(S_reg - regularization, min=0))
                    Vh_orig = torch.diag(1.0 / (S_orig + 1e-10)) @ U_reg.T @ tensor
                    return U_reg, S_orig, Vh_orig
            else:
                raise e

    if dev.type == 'mps':
        # MPS may not support all SVD variants - use CPU fallback
        A_cpu = A.detach().to('cpu').to(torch.float32)
        U, S, Vh = _robust_svd(A_cpu)
        return (
            U.to(dev, dtype=dtype, non_blocking=True),
            S.to(dev, dtype=dtype, non_blocking=True),
            Vh.to(dev, dtype=dtype, non_blocking=True)
        )
    else:
        # Native device supports SVD
        return _robust_svd(A)


@torch.no_grad()
def mps_safe_eigh(A: torch.Tensor, UPLO: str = 'L') -> tuple:
    """
    Eigendecomposition with MPS fallback.
    
    Args:
        A: Symmetric/Hermitian input tensor [n, n]
        UPLO: Whether to use upper ('U') or lower ('L') triangle
        
    Returns:
        eigenvalues, eigenvectors: On original device/dtype
    """
    dev, dtype = A.device, A.dtype
    
    if dev.type == 'mps':
        # MPS may not support eigendecomposition - use CPU fallback
        A_cpu = A.detach().to('cpu', torch.float32, copy=True)
        eigenvals, eigenvecs = torch.linalg.eigh(A_cpu, UPLO=UPLO)
        return (
            eigenvals.to(dev, dtype=dtype, non_blocking=True),
            eigenvecs.to(dev, dtype=dtype, non_blocking=True)
        )
    else:
        # Native device supports eigendecomposition
        return torch.linalg.eigh(A, UPLO=UPLO)


@torch.no_grad()
def mps_safe_norm(A: torch.Tensor, ord: str = 'fro') -> torch.Tensor:
    """
    Matrix norm computation with MPS fallback.

    Args:
        A: Input tensor
        ord: Norm type ('fro', 2, -2, 1, -1, 'nuc')

    Returns:
        Norm value on original device/dtype
    """
    dev, dtype = A.device, A.dtype

    if dev.type == 'mps' and ord == 2:
        # Spectral norm (ord=2) uses SVD internally, which may fail on MPS
        A_cpu = A.detach().to('cpu', torch.float32, copy=True)
        norm_val = torch.linalg.norm(A_cpu, ord=ord)
        return norm_val.to(dev, dtype=dtype, non_blocking=True)
    else:
        # Native device supports this norm or it's a simple norm
        return torch.linalg.norm(A, ord=ord)


@torch.no_grad()
def safe_procrustes(M: torch.Tensor, rel_rank_tol: float = 1e-6, jitters: tuple = (0.0, 1e-6, 1e-4)) -> torch.Tensor:
    """
    Production-grade Orthogonal Procrustes solution Q = UV^T with guarded SVD and polar fallback.

    The Orthogonal Procrustes optimum is Q = UV^T from the SVD of M; do the SVD
    in float64 on CPU with a tiny diagonal jitter ladder. If SVD still balks,
    compute the polar factor with Newton-Schulz (the nearest orthogonal matrix too).

    Args:
        M: Cross-covariance matrix [k, k]
        rel_rank_tol: Relative threshold for rank determination (1e-6 * σ_max)
        jitters: Jitter values for SVD stabilization ladder

    Returns:
        Q: Orthogonal matrix minimizing ||C_v - C_t @ Q||_F^2

    References:
        - Schönemann (1966): Orthogonal Procrustes solution
        - Higham & Nakatsukasa: Polar decomposition for nearest orthogonal matrix
    """
    dev, dt = M.device, M.dtype
    M64 = (M.to("cpu") if dev.type == "mps" else M).to(torch.float64).detach()
    I = torch.eye(M64.size(0), dtype=M64.dtype)

    for j in jitters:
        try:
            U, S, Vh = torch.linalg.svd(M64 + j*I)
            # rank guard to avoid rotations in near-null subspace
            Smax = S.max() + 1e-30
            keep = S / Smax > rel_rank_tol
            if keep.any():
                Q = (U @ Vh).to(dev, dtype=dt)
            else:
                Q = I.to(dev, dtype=dt)
            return Q
        except RuntimeError:
            pass
    return polar_orthogonal(M)  # final fallback


@torch.no_grad()
def polar_orthogonal(M: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """
    Newton-Schulz iteration for nearest orthogonal factor (Procrustes fallback).

    Computes the nearest orthogonal matrix via polar decomposition using
    GPU-friendly matrix multiplications. The polar factor equals the closest
    orthogonal matrix as well; the Newton-Schulz iteration is a standard,
    rapidly convergent way to compute it.

    Args:
        M: Input matrix [k, k]
        iters: Number of Newton-Schulz iterations (12 is typically sufficient)

    Returns:
        Q: Orthogonal matrix (nearest orthogonal factor to M)

    References:
        - Higham & Nakatsukasa: Stable polar decomposition algorithms
        - Newton-Schulz: Iterative matrix square root for polar factor
    """
    # Newton-Schulz for nearest orthogonal factor
    dev, dt = M.device, M.dtype
    I = torch.eye(M.size(0), device=dev, dtype=dt)
    X = M / (M.norm(p='fro') + 1e-12)
    for _ in range(iters):
        X = 0.5 * X @ (3*I - X.transpose(-1, -2) @ X)
    return X


@torch.no_grad()
def safe_pca_projection(X: torch.Tensor, n_components: int = 64) -> tuple:
    """
    Robust PCA projection using randomized SVD on CPU/float64.

    Args:
        X: Input features [n_samples, n_features]
        n_components: Target dimensionality

    Returns:
        X_proj: Projected features [n_samples, n_components]
        projection_matrix: For transforming new data [n_features, n_components]
    """
    dev, dtype = X.device, X.dtype
    n_samples, n_features = X.shape

    # Use smaller of requested components or available dimensions
    n_components = min(n_components, n_samples - 1, n_features)

    # Center and move to CPU for stability
    X_centered = X - X.mean(dim=0, keepdim=True)

    # Handle MPS device: move to CPU first, then convert to float64
    if X_centered.device.type == 'mps':
        X64 = X_centered.detach().to('cpu').to(torch.float64)
    else:
        X64 = X_centered.detach().to('cpu', torch.float64)

    try:
        # Randomized SVD for robustness with ill-conditioned matrices
        if n_features > 200 or n_samples < n_features:
            # Use randomized SVD - designed for p >> n and ill-conditioned cases
            # Extra oversampling (q) and power iterations (niter) for stability
            q = min(n_components + 20, n_features)  # Oversampling for accuracy
            U, S, Vh = torch.svd_lowrank(X64, q=q, niter=4)
            # Truncate to requested components
            U, S, Vh = U[:, :n_components], S[:n_components], Vh[:, :n_components]
        else:
            # Standard SVD for smaller, well-conditioned matrices
            U, S, Vh = torch.linalg.svd(X64, full_matrices=False)
            U, S, Vh = U[:, :n_components], S[:n_components], Vh[:n_components, :].T  # Transpose Vh to match svd_lowrank format

        # Project data: X_proj = U * S (principal components)
        X_proj = U @ torch.diag(S)

        # Projection matrix for new data: P = V (columns of V)
        # For new data: X_new @ P where P is [n_features, n_components]
        # Note: torch.svd_lowrank returns Vh as [n_features, n_components], not [n_components, n_features]
        projection_matrix = Vh  # [n_features, n_components]

        return (
            X_proj.to(dev, dtype=dtype),
            projection_matrix.to(dev, dtype=dtype)
        )

    except Exception as e:
        # Fallback: return original data (truncated if necessary)
        logging.warning(f"PCA projection failed ({e}), using truncated original features")
        if n_features > n_components:
            return X[:, :n_components], torch.eye(n_features, n_components, device=dev, dtype=dtype)
        else:
            return X, torch.eye(n_features, device=dev, dtype=dtype)


@torch.no_grad()
def shrinkage_covariance(X: torch.Tensor, shrinkage: float = None, min_shrinkage: float = 1e-6) -> torch.Tensor:
    """
    Ledoit-Wolf shrinkage covariance estimation for p >> n numerical stability.

    Prevents ill-conditioning in high-dimensional, low-sample regimes by
    shrinking sample covariance toward scaled identity matrix.

    Args:
        X: Input features [n_samples, n_features]
        shrinkage: Manual shrinkage parameter (if None, use Ledoit-Wolf estimate)
        min_shrinkage: Minimum shrinkage to ensure positive definiteness

    Returns:
        Regularized covariance matrix [n_features, n_features]

    References:
        - Ledoit & Wolf (2004): Optimal shrinkage for p >> n
        - Chen et al.: Shrinkage estimation in high dimensions
    """
    n_samples, n_features = X.shape

    # Center the data
    X_centered = X - X.mean(dim=0, keepdim=True)

    # Sample covariance
    cov_sample = (X_centered.T @ X_centered) / (n_samples - 1)

    if shrinkage is None:
        # Ledoit-Wolf optimal shrinkage for p >> n case
        # Enhanced formula: accounts for finite sample effects
        ratio = n_features / n_samples
        if ratio > 0.5:  # High-dimensional regime
            # Asymptotic optimal shrinkage
            shrinkage = ratio / (1 + ratio)
        else:
            # Finite sample correction
            shrinkage = (n_features - 2) / ((n_samples + 2) * (n_features + 2))

        # Ensure minimum shrinkage for numerical stability
        shrinkage = max(shrinkage, min_shrinkage)
        shrinkage = min(shrinkage, 1.0)

    # Shrinkage target: scaled identity (trace-preserving)
    trace_cov = torch.trace(cov_sample)
    target = (trace_cov / n_features) * torch.eye(n_features, device=X.device, dtype=X.dtype)

    # Shrinkage estimator: convex combination
    cov_shrunk = (1 - shrinkage) * cov_sample + shrinkage * target

    return cov_shrunk


@torch.no_grad()
def shrink_cov(M: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """
    Apply Ledoit-Wolf-style shrinkage to covariance matrix.

    Apply shrinkage whenever you form X^T X or cross-covariances.
    This keeps spectra bounded and prevents SLASCL/LAPACK failures.

    Args:
        M: Input matrix [n_samples, n_features]
        lam: Shrinkage parameter (default: 1e-2)

    Returns:
        Shrunk covariance matrix [n_features, n_features]

    References:
        - Ledoit & Wolf: Optimal shrinkage for p >> n
    """
    # M = [n, d], return [d, d]
    C = (M.T @ M) / max(1, M.size(0) - 1)
    eye = torch.eye(C.size(0), device=C.device, dtype=C.dtype)
    return C * (1 - lam) + lam * eye


def get_device_capabilities() -> dict:
    """
    Check which linear algebra operations are supported on current device.
    
    Returns:
        Dict of operation -> supported status
    """
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    capabilities = {}
    
    # Test QR decomposition
    try:
        test_tensor = torch.randn(4, 3, device=device)
        torch.linalg.qr(test_tensor)
        capabilities['qr'] = True
    except (NotImplementedError, RuntimeError):
        capabilities['qr'] = False
    
    # Test SVD
    try:
        test_tensor = torch.randn(4, 3, device=device)
        torch.linalg.svd(test_tensor)
        capabilities['svd'] = True
    except (NotImplementedError, RuntimeError):
        capabilities['svd'] = False
    
    # Test eigendecomposition
    try:
        test_tensor = torch.randn(4, 4, device=device)
        test_tensor = test_tensor @ test_tensor.T  # Make symmetric
        torch.linalg.eigh(test_tensor)
        capabilities['eigh'] = True
    except (NotImplementedError, RuntimeError):
        capabilities['eigh'] = False
    
    return capabilities


if __name__ == "__main__":
    # Test the capabilities
    caps = get_device_capabilities()
    print("Device linear algebra capabilities:")
    for op, supported in caps.items():
        status = "✓" if supported else "✗ (will use CPU fallback)"
        print(f"  {op}: {status}")
