---
type: "agent_requested"
description: "Requirements Document AGENT SHOULD FOLLOW"
---
# Requirements Document

## Introduction

This document outlines the requirements for implementing UM-CB-DD++ (Unsupervised Multimodal Concept-Bottleneck Dataset Distillation), a novel framework for creating compact, interpretable, and auditable multimodal datasets. The system combines unsupervised concept discovery, sparse gating mechanisms, and concept-bottleneck generative modeling to synthesize high-fidelity image-caption pairs from learned prototypes. The implementation must be production-ready, theoretically sound, and capable of running in Google Colab environments with real datasets.

## Requirements

### Requirement 1: Data Pipeline and Dataset Integration

**User Story:** As a researcher, I want to load and preprocess real multimodal datasets (Flickr30k, MS-COCO, MIMIC-CXR) so that I can train the UM-CB-DD++ framework on authentic data with proper splits and preprocessing.

#### Acceptance Criteria

1. WHEN the system initializes THEN it SHALL download Flickr30k dataset from Kaggle using provided credentials and exact Karpathy JSON file (dataset_flickr30k.json)
2. WHEN the system initializes THEN it SHALL download MS-COCO 2014 dataset with official URLs and exact Karpathy JSON files (dataset_coco.json) for standardized 113k/5k/5k splits
3. WHEN MIMIC-CXR is requested THEN the system SHALL provide a placeholder loader that gracefully handles missing data
4. WHEN preprocessing images for feature extraction THEN the system SHALL resize shortest side to 224 then center-crop 224x224, and normalize with CLIP mean/std (for CLIP ViT-L/14 encoding only)
5. WHEN preprocessing text THEN the system SHALL tokenize with CLIP tokenizer to max 77 tokens with padding/truncation
6. WHEN caching features THEN the system SHALL extract frozen CLIP features once and store as numpy memmap/pt shards
7. WHEN in development mode THEN the system SHALL provide subset samplers (e.g., 5k samples) for efficient testing

### Requirement 2: Frozen Encoder Integration

**User Story:** As a researcher, I want to use frozen pre-trained encoders (CLIP, Bio-CLIP) so that I can leverage established feature representations without additional training overhead.

#### Acceptance Criteria

1. WHEN loading encoders THEN the system SHALL use CLIP ViT-L/14 for general domain vision and text encoding
2. WHEN processing clinical data THEN the system SHALL provide Bio-CLIP placeholder integration
3. WHEN extracting features THEN encoders SHALL be set to eval mode with torch.no_grad()
4. WHEN storing features THEN the system SHALL save final pooled embeddings in format A_v ∈ R^(N×d_v), A_t ∈ R^(N×d_t)
5. WHEN using CLIP ViT-L/14 THEN the system SHALL extract 768-dimensional pooled embeddings for both vision and text modalities

### Requirement 3: Stage 1 - Whitened Joint Sparse Concept Discovery

**User Story:** As a researcher, I want to discover shared cross-modal concepts through stabilized whitening and joint sparse coding so that I can identify interpretable semantic concepts without supervision.

#### Acceptance Criteria

1. WHEN performing whitening THEN the system SHALL use Ledoit-Wolf covariance estimation with eigenvalue flooring (10^-5)
2. WHEN dealing with high dimensions THEN the system SHALL use randomized SVD for top-r spectrum computation
3. WHEN optimizing the joint objective THEN the system SHALL implement S-BCD with FISTA for U-subproblem and QR retraction for C-subproblem
4. WHEN computing alignment THEN the system SHALL enforce CCA-consistent constraints with tr(C_v^T Σ_vt^w C_t)
5. WHEN modeling residuals THEN the system SHALL use shallow MLPs (1-2 layers) with spectral normalization and Jacobian penalties
6. WHEN completing discovery THEN the system SHALL de-whiten concepts for interpretation: C_v^orig = Σ_vv^(1/2) C_v
7. WHEN training THEN the system SHALL persist whitening matrices W_v, W_t and concept dictionaries C_v^orig, C_t^orig

### Requirement 4: Stage 2 - Input-Dependent Global Sparse Gating

**User Story:** As a researcher, I want to implement a calibrated multimodal sparse gating mechanism so that I can select relevant concepts for each input while maintaining global sparsity across the dataset.

#### Acceptance Criteria

1. WHEN computing similarities THEN the system SHALL use cosine similarity between normalized features and concept vectors
2. WHEN calibrating concepts THEN the system SHALL apply per-concept EMA-based standardization (γ_j, b_j parameters)
3. WHEN mixing modalities THEN the system SHALL use adaptive mixing: s_j = α_j * s_vj + (1-α_j) * s_tj with learnable α_j
4. WHEN thresholding THEN the system SHALL apply ReLU(s_j - o_j) with learnable thresholds o_j
5. WHEN enforcing sparsity THEN the system SHALL combine Elastic-Net penalty with differentiable Gumbel-TopK cap
6. WHEN training THEN the system SHALL anneal Gumbel temperature from 1.0 to 0.1 using cosine schedule for stability
7. WHEN preventing collapse THEN the system SHALL implement concept dropout and minimum activation constraints

### Requirement 5: Stage 3 - Concept-Bottleneck Generative Modeling

**User Story:** As a researcher, I want to condition heterogeneous generators (diffusion for images, autoregressive for text) using a unified concept-token interface so that I can generate coherent multimodal content from sparse concept representations.

#### Acceptance Criteria

1. WHEN creating concept tokens THEN the system SHALL maintain embedding table W_emb ∈ R^(k×1024) for SD-2.x OpenCLIP ViT-H/14 compatibility (cross_attention_dim=1024)
2. WHEN selecting concepts THEN the system SHALL use Top-M indices from π with Gumbel-TopK during training
3. WHEN scaling values THEN the system SHALL bound magnitudes with tanh(κ * π_j)
4. WHEN implementing vision generation THEN the system SHALL use SD-2.1-base with cross_attention_dim=1024
5. WHEN implementing text generation THEN the system SHALL use GPT-2 with cross-attention and learned linear adapter projections (1024→768 for GPT-2-base) for cross-attention keys/values
6. WHEN preventing leakage THEN the system SHALL enforce orthogonality constraints between concept and residual tokens
7. WHEN monitoring attention THEN the system SHALL track attention mass distribution and apply HSIC regularization
8. WHEN training diffusion THEN the system SHALL use MSE noise prediction loss with VAE latent scaling factor 0.18215 (SD-2.1 standard)

### Requirement 6: Stage 4 - Unsupervised Prototype Distillation

**User Story:** As a researcher, I want to create concept-activation prototypes through K-center clustering and manifold-aware refinement so that I can synthesize a compact, representative dataset with coverage guarantees.

#### Acceptance Criteria

1. WHEN clustering concepts THEN the system SHALL use greedy Gonzalez K-center algorithm for 2-approximation coverage
2. WHEN refining prototypes THEN the system SHALL optimize through frozen generator using PGD with L1-ball projection
3. WHEN projecting to L1 ball THEN the system SHALL use Duchi algorithm for efficient projection
4. WHEN stopping refinement THEN the system SHALL use metric-driven early stopping based on validation CLIPScore
5. WHEN synthesizing text THEN the system SHALL build TF-IDF keyword sets and use LM for fluent paraphrasing
6. WHEN generating pairs THEN the system SHALL sample 3-5 pairs per prototype using low-discrepancy noise
7. WHEN quality control THEN the system SHALL apply calibrated CLIPScore threshold (p-th percentile of real data)
8. WHEN verifying concepts THEN the system SHALL ensure π(x̂_v, x̂_t) similarity to μ_c* above cosine threshold

### Requirement 7: Evaluation and Metrics Framework

**User Story:** As a researcher, I want comprehensive evaluation metrics and ablation studies so that I can validate the framework's performance, interpretability, and theoretical properties.

#### Acceptance Criteria

1. WHEN measuring distillation efficacy THEN the system SHALL evaluate downstream tasks (retrieval R@K, captioning CIDEr/SPICE)
2. WHEN assessing generation quality THEN the system SHALL compute FID, CLIPScore, and LPIPS metrics
3. WHEN analyzing interpretability THEN the system SHALL report per-sample and global sparsity statistics
4. WHEN conducting ablations THEN the system SHALL test 7 key components (whitening, residuals, calibration, etc.)
5. WHEN auditing concepts THEN the system SHALL implement concept erasure and reversibility testing
6. WHEN analyzing blindspots THEN the system SHALL train SAE on CLIP activations and compute overlap with discovered concepts
7. WHEN evaluating fairness THEN the system SHALL analyze concept activation disparities across demographics (MIMIC-CXR)

### Requirement 8: Training Infrastructure and Optimization

**User Story:** As a researcher, I want a robust training infrastructure with staged optimization and memory efficiency so that I can train the complex multi-stage framework reliably in resource-constrained environments.

#### Acceptance Criteria

1. WHEN training stages THEN the system SHALL freeze earlier components: Stage 1→2→3→4 with strict isolation
2. WHEN optimizing memory THEN the system SHALL use AMP, gradient accumulation, and gradient clipping (1.0)
3. WHEN scheduling learning THEN the system SHALL use cosine annealing with warmup and early stopping (patience=5)
4. WHEN checkpointing THEN the system SHALL save best models by validation metrics with deterministic seeds
5. WHEN running in Colab THEN the system SHALL provide "dev mode" with small subsets and reduced resolution
6. WHEN handling data THEN the system SHALL use persistent_workers=True and pin_memory=True for efficiency
7. WHEN debugging THEN the system SHALL provide comprehensive logging of orthogonality norms, sparsity stats, and attention patterns

### Requirement 9: Mathematical Implementation Accuracy

**User Story:** As a researcher, I want mathematically precise implementations of all theoretical components so that the system faithfully represents the research methodology without approximation errors.

#### Acceptance Criteria

1. WHEN implementing FISTA THEN the system SHALL use standard proximal gradient with Nesterov acceleration and backtracking
2. WHEN solving Procrustes THEN the system SHALL use orthogonal solution via SVD (Schönemann method)
3. WHEN computing HSIC THEN the system SHALL use unbiased empirical estimator with RBF kernels and median heuristic
4. WHEN implementing Gumbel-TopK THEN the system SHALL use sampling-without-replacement with straight-through estimator
5. WHEN performing whitening THEN the system SHALL maintain numerical stability with eigenvalue flooring and proper conditioning
6. WHEN optimizing on Stiefel manifold THEN the system SHALL use QR retraction and proper tangent space projections
7. WHEN computing gradients THEN the system SHALL implement exact derivatives for all custom loss terms

#### Mathematical Implementation References

- Whitening: Ledoit-Wolf covariance shrinkage (scikit-learn implementation)
- FISTA: Proximal gradient with Nesterov acceleration and backtracking (Beck & Teboulle, 2009)
- Procrustes: Orthogonal solution via SVD (Schönemann, 1966)
- HSIC: Unbiased empirical estimator with RBF kernels (Gretton et al.)
- Gumbel-TopK: Sampling without replacement with straight-through estimator (Kool et al., 2019)
- L1-ball projection: Efficient projection algorithm (Duchi et al., 2008)
- K-center clustering: Greedy 2-approximation algorithm (Gonzalez, 1985)

### Requirement 10: Colab Environment and Deployment

**User Story:** As a researcher, I want a complete Colab-ready implementation with proper dependency management and credential handling so that I can reproduce results immediately in a cloud environment.

#### Acceptance Criteria

1. WHEN setting up environment THEN the system SHALL install specific versions: torch>=2.2, diffusers>=0.29, transformers>=4.41
2. WHEN handling credentials THEN the system SHALL securely manage Kaggle, HuggingFace, and W&B tokens in session only
3. WHEN organizing code THEN the system SHALL provide modular structure with clear separation of stages and utilities
4. WHEN providing interface THEN the system SHALL include orchestrating Jupyter notebook (colab_setup.ipynb)
5. WHEN configuring runs THEN the system SHALL provide dev.yaml and coco_full.yaml presets
6. WHEN documenting THEN the system SHALL include README with exact commands, expected outputs, and compute requirements
7. WHEN handling failures THEN the system SHALL provide comprehensive error handling and debugging guidance
8. WHEN generating code THEN the system SHALL NOT use emojis and SHALL ensure all syntax is workable and executable