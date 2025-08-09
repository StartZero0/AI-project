---
type: "agent_requested"
description: "Design"
---
# Design Document

## Overview

The UM-CB-DD++ (Unsupervised Multimodal Concept-Bottleneck Dataset Distillation) framework is a sophisticated four-stage pipeline that transforms large multimodal datasets into compact, interpretable, and auditable synthetic datasets. The system combines unsupervised concept discovery, sparse gating mechanisms, concept-bottleneck generative modeling, and prototype-based distillation to create high-fidelity image-caption pairs from learned semantic prototypes.

The design follows a staged optimization strategy where each stage builds upon the previous one, with strict component freezing to ensure training stability. The implementation is optimized for Google Colab environments while maintaining mathematical precision and theoretical soundness.

## Architecture

### High-Level System Architecture

```mermaid
graph TB
    subgraph "Data Pipeline"
        A[Real Datasets] --> B[Preprocessing]
        B --> C[Feature Extraction]
        C --> D[Feature Cache]
    end
    
    subgraph "Stage 1: Concept Discovery"
        D --> E[Whitening Transform]
        E --> F[Joint Sparse Coding]
        F --> G[Concept Dictionaries]
    end
    
    subgraph "Stage 2: Sparse Gating"
        G --> H[Similarity Computation]
        H --> I[Calibration & Mixing]
        I --> J[Sparse Gate π(x)]
    end
    
    subgraph "Stage 3: Generation"
        J --> K[Concept Tokens]
        K --> L[Vision Generator SD-2.1]
        K --> M[Text Generator GPT-2]
    end
    
    subgraph "Stage 4: Distillation"
        J --> N[K-Center Clustering]
        N --> O[Prototype Refinement]
        O --> P[Synthetic Dataset]
    end
    
    subgraph "Evaluation"
        P --> Q[Quality Metrics]
        P --> R[Downstream Tasks]
        P --> S[Audit Framework]
    end
```

### Component Interaction Flow

1. **Data Flow**: Real datasets → Preprocessing → Frozen encoders → Feature cache
2. **Discovery Flow**: Cached features → Whitening → Joint sparse coding → Concept dictionaries
3. **Gating Flow**: Input features + Concepts → Similarity → Calibration → Sparse activations
4. **Generation Flow**: Sparse activations → Concept tokens → Dual generators → Synthetic pairs
5. **Distillation Flow**: All activations → Clustering → Refinement → Final dataset

### Staged Training Strategy

The system employs strict staged training with component freezing:

- **Stage 1**: Train concept discovery (C_v, C_t, ψ_v, ψ_t, U, U_v, U_t) | Freeze: Encoders
- **Stage 2**: Train gating mechanism (α_j, o_j, calibration) | Freeze: Encoders + Stage 1
- **Stage 3**: Train generators (UNet, GPT-2, concept embeddings) | Freeze: Encoders + Stages 1-2
- **Stage 4**: Execute distillation (clustering, refinement) | Freeze: All previous stages

## Components and Interfaces

### 1. Data Pipeline Components

#### DatasetLoader
```python
class DatasetLoader:
    """Handles loading and preprocessing of multimodal datasets"""
    
    def load_flickr30k(self, kaggle_credentials: dict) -> Dataset
    def load_coco(self, data_dir: str) -> Dataset  
    def load_mimic_cxr(self, data_dir: str) -> Optional[Dataset]
    def get_karpathy_splits(self, dataset_name: str) -> dict
```

#### FeatureExtractor
```python
class FeatureExtractor:
    """Extracts and caches frozen encoder features"""
    
    def __init__(self, clip_model: str = "openai/clip-vit-large-patch14")
    def extract_vision_features(self, images: Tensor) -> Tensor  # [N, 768]
    def extract_text_features(self, texts: List[str]) -> Tensor  # [N, 768]
    def cache_features(self, dataset: Dataset, cache_dir: str)

class BioClipFeatureExtractor:
    """Placeholder for Bio-CLIP features (MIMIC-CXR)"""
    
    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            warnings.warn("Bio-CLIP dataset not present - using CLIP fallback")
            self.fallback_extractor = FeatureExtractor()
    
    def extract_vision_features(self, images: Tensor) -> Tensor  # [N, 768]
    def extract_text_features(self, texts: List[str]) -> Tensor  # [N, 768]
```

#### FeatureCache
```python
class FeatureCache:
    """Memory-mapped feature storage for efficient access"""
    
    def __init__(self, cache_dir: str)
    def load_features(self, split: str) -> Tuple[Tensor, Tensor]  # A_v, A_t
    def get_subset(self, indices: List[int]) -> Tuple[Tensor, Tensor]
```

### 2. Stage 1: Concept Discovery Components

#### WhiteningTransform
```python
class WhiteningTransform:
    """Stabilized whitening with Ledoit-Wolf covariance estimation"""
    
    def __init__(self, regularization: float = 1e-5)
    def fit(self, features_v: Tensor, features_t: Tensor)
    def transform(self, features_v: Tensor, features_t: Tensor) -> Tuple[Tensor, Tensor]
    def inverse_transform(self, whitened_v: Tensor, whitened_t: Tensor) -> Tuple[Tensor, Tensor]
    
    # Internal components
    def _ledoit_wolf_covariance(self, X: Tensor) -> Tensor
    def _randomized_svd(self, X: Tensor, n_components: int) -> Tuple[Tensor, Tensor, Tensor]
    def _eigenvalue_floor(self, eigenvals: Tensor, floor: float) -> Tensor
```

#### JointSparseCoding
```python
class JointSparseCoding(nn.Module):
    """Joint sparse coding with CCA-consistent alignment"""
    
    def __init__(self, d_v: int, d_t: int, k: int, k_res: int = 64):
        # Concept dictionaries on Stiefel manifold
        self.C_v = nn.Parameter(torch.randn(d_v, k))  # Orthogonal
        self.C_t = nn.Parameter(torch.randn(d_t, k))  # Orthogonal
        
        # Residual MLPs with spectral normalization
        # Input: [U, U_v] -> Output: r_v ∈ R^{d_v} where U_v ∈ R^{k_res}
        self.psi_v = SpectralNormMLP(k + k_res, d_v, 2)  # [U, U_v] -> r_v
        # Input: [U, U_t] -> Output: r_t ∈ R^{d_t} where U_t ∈ R^{k_res}
        self.psi_t = SpectralNormMLP(k + k_res, d_t, 2)  # [U, U_t] -> r_t
        
        # Procrustes alignment matrix
        self.Q = nn.Parameter(torch.eye(k))
    
    def forward(self, h_v: Tensor, h_t: Tensor) -> Dict[str, Tensor]
    def compute_loss(self, outputs: Dict[str, Tensor], 
                    sigma_vt_w: Tensor, hyperparams: Dict[str, float]) -> Tensor
    def compute_jacobian_penalty(self, residuals: Tensor, inputs: Tensor) -> Tensor
```

#### StochasticBlockCoordinateDescent
```python
class StochasticBlockCoordinateDescent:
    """S-BCD optimizer with FISTA for U and manifold updates for C"""
    
    def __init__(self, model: JointSparseCoding, lr_u: float, lr_c: float)
    def step_u_subproblem(self, batch_data: Dict[str, Tensor]) -> Tensor
    def step_c_subproblem(self, batch_data: Dict[str, Tensor])
    def fista_with_backtracking(self, grad_fn: Callable, x: Tensor, 
                               lipschitz_est: float) -> Tuple[Tensor, float]
    def qr_retraction(self, C: Tensor, grad_C: Tensor, lr: float) -> Tensor
    def procrustes_update(self, C_v: Tensor, C_t: Tensor) -> Tensor  # Epoch-wise SVD update
```

### 3. Stage 2: Sparse Gating Components

#### MultimodalGate
```python
class MultimodalGate(nn.Module):
    """Calibrated multimodal sparse gating mechanism"""
    
    def __init__(self, k: int, ema_decay: float = 0.99):
        # Per-concept calibration parameters
        self.gamma = nn.Parameter(torch.ones(k))
        self.beta = nn.Parameter(torch.zeros(k))
        
        # Modality mixing weights
        self.alpha_logits = nn.Parameter(torch.zeros(k))
        
        # Learnable thresholds
        self.thresholds = nn.Parameter(torch.zeros(k))
        
        # EMA statistics for calibration (frozen during Stage 3)
        self.register_buffer('ema_mean', torch.zeros(k))
        self.register_buffer('ema_var', torch.ones(k))
        self.freeze_ema = False  # Set True after Stage 2
    
    def forward(self, h_v: Tensor, h_t: Tensor, 
               concepts_v: Tensor, concepts_t: Tensor) -> Tensor
    def compute_similarities(self, h: Tensor, concepts: Tensor) -> Tensor
    def calibrate_similarities(self, similarities: Tensor) -> Tensor
    def mix_modalities(self, sim_v: Tensor, sim_t: Tensor) -> Tensor
    def apply_thresholding(self, mixed_sims: Tensor) -> Tensor
```

#### GlobalSparsityRegularizer
```python
class GlobalSparsityRegularizer:
    """Hybrid Elastic-Net + Gumbel-TopK regularization"""
    
    def __init__(self, lambda_l1: float, lambda_l2: float, 
                 top_k: int, temperature: float = 1.0, dropout_rate: float = 0.1):
        # Gumbel-TopK without replacement (Kool et al.)
        self.gumbel_topk = GumbelTopKWithoutReplacement(top_k, temperature)
        self.concept_dropout = nn.Dropout(dropout_rate)
        self.min_activation_target = 0.01  # Prevent gate collapse
    
    def elastic_net_loss(self, activations: Tensor) -> Tensor  # Dataset-level L1/L2
    def gumbel_topk_loss(self, activations: Tensor) -> Tensor  # With straight-through
    def anneal_temperature(self, epoch: int, total_epochs: int)  # 1.0 -> 0.1 cosine
    def apply_concept_dropout(self, activations: Tensor) -> Tensor
    def min_activation_penalty(self, dataset_activations: Tensor) -> Tensor
    def update_dataset_statistics(self, batch_activations: Tensor):
        # Accumulate dataset-level stats for Elastic-Net (periodic aggregation)
```

### 4. Stage 3: Generation Components

#### ConceptTokenInterface
```python
class ConceptTokenInterface(nn.Module):
    """Unified concept-token interface for heterogeneous generators"""
    
    def __init__(self, k: int, embed_dim: int = 1024, n_residual: int = 8, max_tokens: int = 77):
        # Master concept embedding table (SD-2.x: 1024-dim, 77 tokens max)
        self.W_emb = nn.Parameter(torch.randn(k, embed_dim))
        
        # Residual token pool (ensure M + n_residual <= 77)
        self.W_res = nn.Parameter(torch.randn(n_residual, embed_dim))
        
        # Learnable scaling parameter for tanh(κ * π_j)
        self.kappa = nn.Parameter(torch.ones(1))
        
        # Orthogonality constraint
        self.orthogonality_weight = 1.0
        self.max_tokens = max_tokens
    
    def forward(self, pi: Tensor, top_m: int) -> Tuple[Tensor, Tensor]
    def select_top_concepts(self, pi: Tensor, top_m: int) -> Tuple[Tensor, Tensor]
    def scale_activations(self, pi_selected: Tensor) -> Tensor  # Uses learnable self.kappa
    def compute_orthogonality_loss(self) -> Tensor
    def _enforce_token_budget(self, top_m: int, n_residual: int):
        # Assert top_m + n_residual <= 77, drop residual tokens if needed
        assert top_m + n_residual <= self.max_tokens
```

#### VisionGenerator
```python
class VisionGenerator(nn.Module):
    """SD-2.1 based vision generator with concept conditioning"""
    
    def __init__(self, model_id: str = "stabilityai/stable-diffusion-2-1"):
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
        self.scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        
        # Verify SD-2.x: cross_attention_dim=1024 (OpenCLIP ViT-H/14)
        assert self.unet.config.cross_attention_dim == 1024
        
        # Freeze VAE, train UNet
        self.vae.requires_grad_(False)
        
    def forward(self, concept_tokens: Tensor, attention_mask: Tensor, 
               timesteps: Tensor, noise: Tensor) -> Tensor
    def encode_images(self, images: Tensor) -> Tensor  # Apply 0.18215 scaling
    def decode_latents(self, latents: Tensor) -> Tensor  # Remove 0.18215 scaling
    def compute_generation_loss(self, pred_noise: Tensor, target_noise: Tensor,
                               generated_image: Tensor, generated_text: str,
                               clip_model: nn.Module) -> Dict[str, Tensor]
    def classifier_free_guidance(self, concept_tokens: Tensor, 
                                unconditional_tokens: Tensor, guidance_scale: float = 7.5) -> Tensor
```

#### TextGenerator
```python
class TextGenerator(nn.Module):
    """GPT-2 based text generator with cross-attention"""
    
    def __init__(self, model_name: str = "gpt2", concept_dim: int = 1024):
        config = GPT2Config.from_pretrained(model_name)
        config.add_cross_attention = True
        self.model = GPT2LMHeadModel.from_pretrained(model_name, config=config)
        
        # Adapter for concept tokens (1024 -> 768 for GPT-2)
        self.concept_adapter = nn.Linear(concept_dim, config.hidden_size)
        
    def forward(self, input_ids: Tensor, concept_tokens: Tensor, 
               attention_mask: Tensor) -> Tensor
    def generate(self, concept_tokens: Tensor, max_length: int = 77) -> Tensor
```

#### LeakageMitigator
```python
class LeakageMitigator:
    """Attention monitoring and HSIC-based leakage detection"""
    
    def __init__(self, hsic_weight: float = 0.1):
        self.attention_hooks = []
        self.hsic_weight = hsic_weight
        
    def register_attention_hooks(self, model: nn.Module)
    def compute_attention_leakage(self) -> float
    def compute_hsic_loss(self, concept_repr: Tensor, residual_repr: Tensor) -> Tensor
        # Note: Apply stop_gradient on concept_repr (π) to prevent gate collapse
    def hsic_rbf_kernel(self, X: Tensor, Y: Tensor, sigma: float = None) -> Tensor  # Unbiased estimator
    def median_heuristic_bandwidth(self, X: Tensor, Y: Tensor) -> float
```

### 5. Stage 4: Distillation Components

#### KCenterClustering
```python
class KCenterClustering:
    """Greedy Gonzalez K-center clustering with 2-approximation guarantee"""
    
    def __init__(self, k: int, distance_metric: str = "cosine"):
        self.k = k
        self.distance_metric = distance_metric
        
    def fit(self, concept_activations: Tensor) -> Tuple[Tensor, List[int], float]
    def _greedy_selection(self, X: Tensor) -> Tuple[List[int], float]
    def _compute_distances(self, X: Tensor, centers: Tensor) -> Tensor
```

#### PrototypeRefinement
```python
class PrototypeRefinement:
    """PGD-based prototype refinement with L1-ball projection"""
    
    def __init__(self, vision_gen: VisionGenerator, text_gen: TextGenerator,
                 l1_budget: float = 10.0, lr: float = 0.01):
        self.vision_gen = vision_gen
        self.text_gen = text_gen
        self.l1_budget = l1_budget
        self.lr = lr
        
    def refine_prototypes(self, initial_prototypes: Tensor, 
                         val_data: Dataset, max_iters: int = 100) -> Tensor
    def compute_refinement_loss(self, prototype: Tensor, 
                               generated_image: Tensor, generated_text: Tensor) -> Tensor
    def pgd_objective(self, prototype: Tensor, clip_model: nn.Module) -> Tensor  # Maximize CLIPScore
    def l1_ball_projection(self, x: Tensor, budget: float) -> Tensor  # Duchi algorithm
    def early_stopping_criterion(self, val_scores: List[float], patience: int = 5) -> bool
```

#### SyntheticDatasetGenerator
```python
class SyntheticDatasetGenerator:
    """Final synthesis with quality control and concept verification"""
    
    def __init__(self, vision_gen: VisionGenerator, text_gen: TextGenerator,
                 quality_threshold: float = 0.5):
        self.vision_gen = vision_gen
        self.text_gen = text_gen
        self.quality_threshold = quality_threshold
        
    def generate_dataset(self, refined_prototypes: Tensor, 
                        samples_per_prototype: int = 3) -> List[Tuple[Image, str]]
    def quality_control(self, image: Tensor, text: str, 
                       prototype: Tensor) -> bool
    def compute_calibrated_threshold(self, real_data: Dataset, percentile: float = 50.0) -> float
    def concept_verification(self, generated_pair: Tuple[Tensor, str], 
                           prototype: Tensor, threshold: float = 0.8) -> bool
    def sobol_diversity_sampling(self, prototype: Tensor, n_samples: int) -> List[Tensor]
```

## Data Models

### Core Data Structures

#### ConceptActivation
```python
@dataclass
class ConceptActivation:
    """Sparse concept activation vector"""
    indices: Tensor          # Active concept indices
    values: Tensor          # Activation strengths
    sparsity: float         # Sparsity ratio
    global_budget: int      # Global sparsity constraint
```

#### MultimodalSample
```python
@dataclass
class MultimodalSample:
    """Paired image-text sample with metadata"""
    image: Tensor           # [3, H, W] image tensor
    text: str              # Caption text
    image_features: Tensor  # [768] CLIP vision features
    text_features: Tensor   # [768] CLIP text features
    concept_activation: ConceptActivation
    metadata: Dict[str, Any]
```

#### ConceptPrototype
```python
@dataclass
class ConceptPrototype:
    """Learned concept prototype for distillation"""
    activation: Tensor      # Sparse concept vector
    cluster_id: int        # K-center cluster assignment
    covering_radius: float  # Distance to farthest point in cluster
    keywords: List[str]    # TF-IDF extracted keywords
    refined_activation: Tensor  # PGD-refined version
```

### Training State Management

#### StageCheckpoint
```python
@dataclass
class StageCheckpoint:
    """Checkpoint for staged training"""
    stage: int
    epoch: int
    model_state: Dict[str, Tensor]
    optimizer_state: Dict[str, Any]
    metrics: Dict[str, float]
    hyperparameters: Dict[str, Any]
    timestamp: datetime
```

#### TrainingMetrics
```python
@dataclass
class TrainingMetrics:
    """Comprehensive training metrics"""
    # Stage 1 metrics
    reconstruction_loss: float
    orthogonality_error: float
    cca_alignment: float
    residual_orthogonality: float
    
    # Stage 2 metrics
    sparsity_ratio: float
    global_active_concepts: int
    calibration_stability: float
    
    # Stage 3 metrics
    generation_loss: float
    attention_leakage: float
    hsic_score: float
    clip_score: float
    
    # Stage 4 metrics
    covering_radius: float
    refinement_improvement: float
    quality_acceptance_rate: float
```

## Error Handling

### Exception Hierarchy

```python
class UMCBDDError(Exception):
    """Base exception for UM-CB-DD++ framework"""
    pass

class DatasetError(UMCBDDError):
    """Dataset loading and preprocessing errors"""
    pass

class WhiteningError(UMCBDDError):
    """Whitening transformation errors"""
    pass

class ConvergenceError(UMCBDDError):
    """Optimization convergence failures"""
    pass

class GenerationError(UMCBDDError):
    """Generative model errors"""
    pass

class QualityControlError(UMCBDDError):
    """Quality control and verification errors"""
    pass
```

### Error Recovery Strategies

1. **Dataset Errors**: Graceful fallback to smaller subsets, automatic retry with different parameters
2. **Numerical Instability**: Automatic regularization adjustment, gradient clipping, mixed precision fallback
3. **Memory Errors**: Automatic batch size reduction, gradient accumulation increase
4. **Generation Failures**: Retry with different random seeds, fallback to simpler conditioning
5. **Quality Control**: Adaptive threshold adjustment, prototype re-refinement

## Testing Strategy

### Unit Testing Framework

#### Mathematical Component Tests
```python
class TestWhiteningTransform(unittest.TestCase):
    def test_covariance_estimation_accuracy(self)
    def test_eigenvalue_flooring(self)
    def test_inverse_transform_consistency(self)
    def test_numerical_stability(self)

class TestJointSparseCoding(unittest.TestCase):
    def test_orthogonality_constraints(self)
    def test_cca_alignment_computation(self)
    def test_gradient_computation(self)
    def test_procrustes_solution(self)
```

#### Integration Tests
```python
class TestStagedTraining(unittest.TestCase):
    def test_stage_isolation(self)
    def test_checkpoint_consistency(self)
    def test_memory_efficiency(self)
    def test_convergence_properties(self)
```

#### End-to-End Tests
```python
class TestFullPipeline(unittest.TestCase):
    def test_flickr30k_small_subset(self)
    def test_synthetic_dataset_quality(self)
    def test_downstream_task_performance(self)
    def test_audit_framework_functionality(self)
```

### Performance Benchmarks

1. **Memory Usage**: Track peak GPU/CPU memory across all stages
2. **Training Speed**: Measure samples/second for each stage
3. **Quality Metrics**: FID, CLIPScore, LPIPS on validation sets
4. **Sparsity Metrics**: Per-sample and global sparsity statistics
5. **Convergence Speed**: Epochs to convergence for each stage

### Validation Protocols

1. **Mathematical Correctness**: Verify all equations match research proposal
2. **Numerical Stability**: Test with various data distributions and scales
3. **Reproducibility**: Ensure deterministic results with fixed seeds
4. **Scalability**: Test with different dataset sizes and concept counts
5. **Interpretability**: Validate concept coherence and audit functionality

## Mathematical Implementation Details

### Stage 1: Joint Sparse Coding Loss Components

The complete loss function implemented in `JointSparseCoding.compute_loss()`:

```
L = L_recon + λ||U||_1 + ν(||U_v||_F^2 + ||U_t||_F^2)
    - γ tr(C_v^T Σ_vt^w C_t)
    + (μ/2) Σ_{•∈{v,t}} ||C_•^T C_• - I||_F^2
    + δ ||C_v - C_t Q||_F^2
    + β ||C_v^T r_v||_F^2 + β ||C_t^T r_t||_F^2
    + η ||Jac(ψ_v)||_F^2 + η ||Jac(ψ_t)||_F^2
```

Where:
- Jacobian penalty uses mini-batch vector-Jacobian products via `torch.autograd.grad`
- Procrustes matrix Q updated via SVD: `Q = V @ U^T` where `U, S, V = svd(C_t^T @ C_v)`
- QR retraction: `C_new = qr(C + lr * grad_C)[0]` for Stiefel manifold constraints
- Σ_vt^w computed once on full whitened training features and kept fixed during Stage 1

### Stage 2: Global Sparsity Implementation

Dataset-level Elastic-Net penalty:
```
L_global = λ_1 * ||π_dataset||_1 + λ_2 * ||π_dataset||_2^2
```

Gumbel-TopK without replacement (Kool et al.):
- Plackett-Luce sampling with straight-through estimator
- Temperature annealing: `τ(t) = 0.1 + 0.9 * cos(π * t / T_max)`

### Stage 3: Composite Generation Loss

```
L_gen = L_diffusion + λ_clip * L_clip_consistency + λ_lpips * L_lpips + λ_hsic * L_hsic
```

Where:
- `L_diffusion`: MSE noise prediction loss
- `L_clip_consistency`: `||CLIP_v(x̂_v) - CLIP_t(x̂_t)||_2^2`
- `L_lpips`: Perceptual loss between generated and reference images
- `L_hsic`: Unbiased HSIC estimator with median heuristic bandwidth (stop-gradient on π)

### Stage 4: PGD Refinement Objective

```
max_μ CLIPScore(G_v(μ), G_t(μ)) - λ_div * diversity_penalty(μ)
s.t. ||μ||_1 ≤ budget
```

Solved via projected gradient descent with Duchi L1-ball projection.

## Implementation References

- **FISTA**: Beck & Teboulle (2009) - Proximal gradient with Nesterov acceleration
- **Procrustes**: Schönemann (1966) - Orthogonal solution via SVD
- **HSIC**: Gretton et al. - Unbiased empirical estimator with RBF kernels
- **Gumbel-TopK**: Kool et al. (2019) - Sampling without replacement + straight-through
- **K-center**: Gonzalez (1985) - Greedy 2-approximation algorithm
- **L1-projection**: Duchi et al. (2008) - Efficient projection onto L1 ball
- **SD-2.x**: Uses OpenCLIP ViT-H/14 (1024-dim, 77 tokens) for cross-attention

This comprehensive design provides a solid foundation for implementing the UM-CB-DD++ framework while maintaining theoretical rigor and practical usability in Google Colab environments.