---
type: "agent_requested"
description: "Implementation Plan the agent should follow."
---
# Implementation Plan

## Overview

This implementation plan converts the UM-CB-DD++ design into a series of discrete coding tasks for systematic development. Each task builds incrementally on previous work, following test-driven development principles and ensuring early validation of core functionality. The plan is structured to enable a coding agent to implement each component with clear objectives and success criteria.

## Implementation Tasks

- [x] 1. Project Setup and Core Infrastructure
  - Initialize Python package structure with proper module organization
  - Set up configuration management system with dev/production presets
  - Implement logging framework with structured output for debugging
  - Create base exception hierarchy for error handling
  - Set up unit testing framework with mathematical precision validators
  - _Requirements: 8.3, 8.4, 8.6, 9.1_

- [x] 2. Data Pipeline Foundation
  - [x] 2.1 Dataset Loading and Preprocessing
    - Implement `DatasetLoader` class with Kaggle API integration for Flickr30k
    - Add MS-COCO 2014 download with official URLs and Karpathy split integration
    - Create `BioClipFeatureExtractor` placeholder for MIMIC-CXR with graceful fallback
    - Implement image preprocessing pipeline (224x224 resize, center-crop, CLIP normalization)
    - Add text preprocessing with CLIP tokenizer (77 tokens, padding/truncation)
    - Implement augmentation policy: standard augmentations (RandomResizedCrop/ColorJitter) for downstream tasks only; no augmentation in Stage-1; mild augmentation optional in Stage-2/3 if it doesn't perturb cached features
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

  - [x] 2.2 Feature Extraction and Caching System
    - Implement `FeatureExtractor` with frozen CLIP ViT-L/14 encoders
    - Create memory-mapped feature caching system for efficient storage/retrieval
    - Add subset sampling functionality for development mode (5k samples)
    - Implement feature validation and consistency checks
    - Create `FeatureCache` class with batch loading and indexing
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 1.6, 1.7_

  - [x] 2.3 Dataset-Level Statistics Precomputation
    - Precompute and persist whitening parameters (eigenvectors, eigenvalues) for consistency
    - Calculate and store fixed Σ_vt^w cross-covariance matrix for CCA alignment
    - Compute per-concept EMA calibration statistics and freeze for Stage 3
    - Calculate real-data CLIPScore percentiles for quality control thresholds
    - Implement single seeding utility for Python/NumPy/PyTorch/cudnn determinism
    - Log exact package versions (torch ≥2.2, diffusers ≥0.29, transformers ≥4.41)
    - _Requirements: 3.1, 4.1, 6.8, 8.7_

- [x] 3. Stage 1: Whitened Joint Sparse Concept Discovery
  - [x] 3.1 Stabilized Whitening Transform Implementation
    - Implement `WhiteningTransform` with Ledoit-Wolf covariance estimation
    - Add eigenvalue flooring mechanism (10^-5 threshold) for numerical stability
    - Create randomized SVD helper for high-dimensional cases
    - Compute whitened cross-covariance Σ_vt^w = W_v^T Σ_vt W_t once on full training set and persist
    - Implement forward and inverse whitening using same stabilized spectrum for consistency
    - Add covariance validation and whitening quality metrics
    - _Requirements: 3.1, 3.2, 9.1, 9.5_

  - [x] 3.2 Joint Sparse Coding Architecture
    - Implement `JointSparseCoding` module with Stiefel manifold constraints
    - Create concept dictionaries C_v, C_t with orthogonality enforcement
    - Add residual MLPs ψ_v, ψ_t with spectral normalization and proper I/O shapes (k + k_res → d_v/d_t)
    - Implement Procrustes alignment matrix Q with epoch-wise SVD updates (Schönemann solution)
    - Add explicit residual-orthogonality term ||C_v^T r_v||_F^2 + ||C_t^T r_t||_F^2 with controllable β weight
    - Add Jacobian penalty computation using vector-Jacobian products
    - Derive encoder dimensions d_v, d_t from model outputs at runtime (don't hardcode 768)
    - _Requirements: 3.3, 3.4, 3.6, 9.1, 9.6_

  - [x] 3.3 Stochastic Block Coordinate Descent Optimizer
    - Implement FISTA algorithm for U-subproblem with soft-thresholding, backtracking Lipschitz search, and duality gap tracking per batch for early stopping heuristics
    - Create true Stiefel manifold updates: project gradients to tangent space (G_⊥ = G - C sym(C^T G)) then QR retraction
    - Add epoch-wise Procrustes update via SVD decomposition with Frobenius norm ||C_v - C_t Q||_F logging
    - Implement complete loss function with all terms from research proposal using fixed Σ_vt^w
    - Add convergence monitoring and orthogonality validation
    - _Requirements: 3.5, 3.7, 9.1, 9.2_

  - [x] 3.4 Concept Discovery Training Loop
    - Implement Stage 1 training pipeline with frozen encoders
    - Add comprehensive logging of orthogonality norms, alignment metrics, and residual-orthogonality terms
    - Create checkpoint saving/loading with concept dictionary persistence and whitening parameters
    - Implement de-whitening for interpretable concept visualization using same stabilized spectrum
    - Add validation metrics and early stopping criteria
    - _Requirements: 3.7, 8.1, 8.4, 8.7_

- [-] 4. Stage 2: Input-Dependent Global Sparse Gating
  - [x] 4.1 Multimodal Similarity and Calibration
    - Implement `MultimodalGate` with cosine similarity computation
    - Add per-concept EMA-based calibration with γ_j, β_j parameters
    - Create adaptive modality mixing with learnable α_j weights
    - Implement learnable thresholding with ReLU activation
    - Add EMA statistics persistence and freezing mechanism for Stage 3
    - _Requirements: 4.1, 4.2, 4.3, 8.1_

  - [x] 4.2 Global Sparsity Regularization System
    - Implement `GlobalSparsityRegularizer` with dataset-level Elastic-Net penalty
    - Add Gumbel-TopK without replacement (Kool et al.) with straight-through estimator
    - Create temperature annealing schedule (1.0 → 0.1 cosine)
    - Implement concept dropout and minimum activation penalty (per-concept mean ≥ τ) to prevent gate collapse
    - Add dataset statistics aggregation for global sparsity tracking with logging
    - _Requirements: 4.4, 4.5, 4.6, 4.7_

  - [ ] 4.3 Sparse Gating Training Pipeline
    - Implement Stage 2 training loop with frozen Stage 1 components
    - Add sparsity monitoring and global concept vocabulary tracking
    - Create validation pipeline for gate stability and calibration quality
    - Implement checkpoint management with EMA statistics persistence
    - Add ablation hooks for regularization component testing
    - _Requirements: 8.1, 8.4, 8.7_

- [ ] 5. Stage 3: Concept-Bottleneck Generative Modeling
  - [ ] 5.1 Unified Concept-Token Interface
    - Implement `ConceptTokenInterface` with 1024-dim embedding table for SD-2.x
    - Add Top-M concept selection with Gumbel-TopK during training
    - Create learnable κ parameter for tanh(κ * π_j) activation scaling
    - Implement residual token pool with orthogonality constraints
    - Add strict token budget enforcement (M + n_residual ≤ 77) with residual dropping priority
    - Validate UNet cross_attention_dim == 1024 at initialization
    - _Requirements: 5.1, 5.2, 5.3, 5.6, 10.4_

  - [ ] 5.2 Vision Generator Implementation
    - Implement `VisionGenerator` using SD-2.1-base with cross_attention_dim=1024 verification
    - Add VAE encoding/decoding with 0.18215 latent scaling
    - Create noise prediction training loop with MSE loss
    - Implement Classifier-Free Guidance for inference with unconditional embeddings
    - Add DDPM/PNDM scheduler integration with configurable steps
    - _Requirements: 5.4, 5.8, 10.1_

  - [ ] 5.3 Text Generator Implementation
    - Implement `TextGenerator` using GPT-2 with cross-attention enabled
    - Add adapter projections (1024 → 768) for concept token compatibility
    - Create cross-entropy language modeling loss with concept conditioning
    - Implement temperature sampling for diverse text generation
    - Add attention mask handling for variable-length concept sequences
    - _Requirements: 5.5, 10.1_

  - [ ] 5.4 Leakage Mitigation System
    - Implement `LeakageMitigator` with attention monitoring hooks
    - Add HSIC regularization with unbiased estimator and RBF kernels using median heuristic bandwidth
    - Implement stop-gradient on π to prevent gate collapse during HSIC optimization
    - Add attention leakage tracking and automatic HSIC activation with λ_HSIC scheduling
    - Create HSIC loss logging and leakage detection thresholds
    - _Requirements: 5.7, 9.1_

  - [ ] 5.5 Composite Generation Loss Implementation
    - Implement complete generation loss: L_gen = L_diffusion + λ_clip L_clip + λ_lpips L_lpips + λ_hsic L_hsic + λ_orth ||W_emb^T W_res||²_F
    - Add cross-modal consistency loss using CLIP encoders
    - Create perceptual loss integration with LPIPS for image fidelity
    - Add orthogonality penalty between concept and residual embeddings
    - Implement loss weighting and scheduling for balanced training
    - Add generation quality monitoring with FID and CLIPScore validation each epoch
    - _Requirements: 5.8, 7.2_

  - [ ] 5.6 Stage 3 Training Pipeline
    - Implement generative training loop with Stage-1 frozen; Stage-2 gate trainable (EMA buffers frozen) with LR_gate ≪ LR_gen
    - Add AMP, gradient accumulation, cosine LR with warmup, and gradient clipping (1.0)
    - Enable xFormers/FlashAttention and gradient checkpointing for UNet/GPT-2 memory efficiency
    - Create dual-generator training coordination (vision + text) with stop-gradient on π in HSIC
    - Implement validation pipeline with quality metrics
    - Add checkpoint management and early stopping based on generation quality
    - _Requirements: 8.1, 8.2, 8.4, 8.7_

- [ ] 6. Stage 4: Unsupervised Prototype Distillation
  - [ ] 6.1 K-Center Clustering Implementation
    - Implement `KCenterClustering` with greedy Gonzalez algorithm (2-approximation)
    - Add distance computation with cosine similarity for concept activations
    - Create covering radius calculation and semantic coverage guarantees
    - Implement cluster validation and prototype diversity metrics
    - Add visualization tools for cluster analysis and prototype inspection
    - _Requirements: 6.1, 9.1_

  - [ ] 6.2 Prototype Refinement System
    - Implement `PrototypeRefinement` with PGD optimization on generator manifold
    - Add CLIPScore maximization objective with diversity regularization
    - Create Duchi L1-ball projection for sparsity constraint enforcement
    - Implement metric-driven early stopping with validation CLIPScore tracking
    - Add prototype quality validation and refinement convergence monitoring
    - _Requirements: 6.2, 6.3, 6.4, 9.1_

  - [ ] 6.3 Synthetic Dataset Generation Pipeline
    - Implement `SyntheticDatasetGenerator` with quality control and concept verification
    - Generate captions with concept-conditioned LM using refined μ*_c as encoder_hidden_states; seed with TF-IDF keywords
    - Create Sobol low-discrepancy sampling for diverse pair generation
    - Implement calibrated CLIPScore threshold using real validation data percentiles (computed once and reused)
    - Add concept verification to ensure generated pairs match prototypes
    - _Requirements: 6.5, 6.6, 6.7, 6.8_

  - [ ] 6.4 Complete Distillation Pipeline
    - Implement end-to-end distillation workflow from clustering to synthesis
    - Add comprehensive quality control with acceptance rate monitoring
    - Create final dataset packaging with metadata and provenance tracking
    - Implement distillation metrics and compression ratio reporting
    - Add synthetic dataset validation and downstream task preparation
    - _Requirements: 8.1, 7.1_

- [ ] 7. Evaluation and Metrics Framework
  - [ ] 7.1 Core Metrics Implementation
    - Implement FID computation using torch-fidelity with InceptionV3 activations exactly as provided
    - Add CLIPScore calculation using torchmetrics with pinned model variant and normalized text preprocessing
    - Create LPIPS integration with defined backbone (Alex/VGG) for perceptual similarity measurement
    - Implement sparsity metrics (per-sample and global) for interpretability analysis
    - Add orthogonality and alignment metrics for mathematical validation
    - _Requirements: 7.1, 7.2, 7.3_

  - [ ] 7.2 Downstream Task Evaluation
    - Implement retrieval evaluation (R@K) for image-text matching tasks
    - Add captioning evaluation with CIDEr/SPICE metrics
    - Create classification evaluation pipeline for discriminative tasks
    - Implement compression ratio and training efficiency measurements
    - Add comparative analysis framework for baseline methods
    - _Requirements: 7.1, 7.4_

  - [ ] 7.3 Ablation Study Framework
    - Implement systematic ablation testing for 7 key components
    - Add statistical significance testing with W&B sweeps and three random seeds; report mean±std
    - Create automated ablation execution with result aggregation
    - Implement component isolation testing for staged training validation
    - Add ablation result visualization and analysis tools
    - _Requirements: 7.4, 7.5_

- [ ] 8. Audit and Interpretability Framework
  - [ ] 8.1 Concept Erasure and Reversibility Testing
    - Implement concept erasure functionality with targeted concept zeroing
    - Add reversibility testing to ensure non-target concepts remain unaffected
    - Create concept activation analysis and visualization tools
    - Implement concept coherence validation and semantic consistency checks
    - Add concept drift monitoring across training stages
    - _Requirements: 7.6.1, 7.3_

  - [ ] 8.2 SAE-Based Blindspot Analysis
    - Implement Sparse Autoencoder training on CLIP activations
    - Add cosine overlap computation between SAE and discovered concepts
    - Create blindspot identification and coverage analysis
    - Implement concept redundancy detection and vocabulary optimization
    - Add interpretability metrics and concept quality assessment
    - _Requirements: 7.6.2, 7.3_

  - [ ] 8.3 Fairness and Bias Auditing
    - Implement demographic disparity analysis for concept activations
    - Add bias detection in synthetic dataset generation
    - Create fairness metrics for clinical contexts (MIMIC-CXR)
    - Implement subgroup analysis and representation validation
    - Add bias mitigation recommendations and corrective measures
    - _Requirements: 7.6.3_

- [ ] 9. Google Colab Integration and Deployment
  - [ ] 9.1 Environment Setup and Dependency Management
    - Create comprehensive Colab setup notebook with all dependencies
    - Implement secure credential management for Kaggle, HuggingFace, W&B
    - Add automatic GPU detection and memory optimization
    - Create development mode configuration with reduced resource requirements
    - Implement error handling and recovery for common Colab issues
    - _Requirements: 10.1, 10.2, 10.7_

  - [ ] 9.2 Memory and Performance Optimization
    - Implement AMP (Automatic Mixed Precision) throughout all training stages
    - Add gradient accumulation and checkpointing for memory efficiency
    - Create batch size auto-tuning based on available GPU memory
    - Implement persistent workers and memory pinning for data loading
    - Add memory monitoring and automatic cleanup mechanisms
    - _Requirements: 8.2, 8.6, 10.5_

  - [ ] 9.3 Orchestration and Workflow Management
    - Create master training script with staged execution and component freezing
    - Implement comprehensive checkpoint management with stage isolation
    - Add progress monitoring and training visualization
    - Create automated hyperparameter validation and sanity checks
    - Implement graceful error recovery and training resumption
    - _Requirements: 8.1, 8.4, 8.7_

  - [ ] 9.4 Hyperparameter Tuning and Sweeps
    - Implement W&B sweeps for systematic tuning of key regularization parameters (λ's, K_cap, temperatures)
    - Add grid/random search over learning rates and sparsity weights
    - Create ablation toggles for component-wise hyperparameter sensitivity analysis
    - Implement automated sweep execution with result aggregation and statistical analysis
    - Add hyperparameter optimization recommendations based on sweep results
    - _Requirements: 7.4, 7.5, 8.7_

- [ ] 10. Documentation and Testing
  - [ ] 10.1 Comprehensive Testing Suite
    - Implement unit tests for all mathematical components with precision validation
    - Add integration tests for staged training pipeline
    - Create end-to-end tests with small dataset subsets
    - Implement performance benchmarks and regression testing
    - Add numerical stability tests for edge cases and boundary conditions
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [ ] 10.2 Documentation and User Guide
    - Create comprehensive README with installation and usage instructions
    - Add mathematical implementation documentation with equation references
    - Create troubleshooting guide for common failure modes
    - Implement code documentation with docstrings and type hints
    - Add example notebooks demonstrating key functionality
    - _Requirements: 10.6, 10.7_

  - [ ] 10.3 Final Integration and Validation
    - Implement complete end-to-end pipeline validation
    - Add reproducibility testing with deterministic seeds
    - Create performance profiling and optimization recommendations
    - Implement final quality assurance and acceptance testing
    - Add deployment validation and production readiness checks
    - _Requirements: 8.7, 9.4, 9.5_

## Task Execution Guidelines

### Development Principles
- **Incremental Development**: Each task builds on previous components with clear dependencies
- **Test-Driven Development**: Implement tests alongside code for immediate validation
- **Mathematical Precision**: Validate all implementations against research proposal equations
- **Memory Efficiency**: Optimize for Colab constraints with AMP and gradient accumulation
- **Error Handling**: Implement comprehensive error recovery for robust operation

### Success Criteria
- **Functional**: All components pass unit and integration tests
- **Mathematical**: Implementations match research proposal with numerical precision
- **Performance**: Training completes within Colab resource constraints
- **Quality**: Generated synthetic datasets meet quality thresholds
- **Reproducible**: Results are deterministic with fixed random seeds

### Validation Checkpoints
- **Stage 1**: Concept orthogonality ≈ I, CCA alignment increasing, whitening quality validated
- **Stage 2**: Global sparsity achieved, gate calibration stable, concept vocabulary controlled
- **Stage 3**: Generation quality (FID, CLIPScore), attention leakage minimized, HSIC effective
- **Stage 4**: Covering radius optimal, prototype refinement converged, quality control effective

This implementation plan provides a systematic pathway to building the complete UM-CB-DD++ framework with clear milestones, validation criteria, and success metrics for each component.