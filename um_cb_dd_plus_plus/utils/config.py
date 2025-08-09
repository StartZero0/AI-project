"""
Configuration management for UM-CB-DD++ framework
"""

import os
import torch
from dataclasses import dataclass
from typing import Optional

@dataclass
class UMCBDDConfig:
    """Configuration class for UM-CB-DD++ framework"""

    # General settings
    seed: int = 42
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    mixed_precision: bool = True
    dev_mode: bool = True  # Use small subsets for development

    # Dataset settings
    dataset_name: str = 'flickr30k'  # 'flickr30k', 'coco', 'mimic_cxr'
    data_dir: str = './data'
    cache_dir: str = './cache'
    dev_subset_size: int = 1000  # Small for local testing

    # Feature extraction
    clip_model: str = 'openai/clip-vit-large-patch14'
    image_size: int = 224
    max_text_length: int = 77

    # Stage 1: Concept Discovery
    num_concepts: int = 64  # Reduced for local testing
    num_residual_concepts: int = 16
    whitening_regularization: float = 1e-5
    lambda_l1: float = 0.01
    lambda_residual: float = 0.001
    lambda_cca: float = 1.0
    lambda_orthogonality: float = 0.1
    lambda_procrustes: float = 0.01
    lambda_jacobian: float = 0.001

    # Stage 2: Sparse Gating
    ema_decay: float = 0.99
    lambda_elastic_l1: float = 0.01
    lambda_elastic_l2: float = 0.001
    top_k_concepts: int = 16  # Reduced for local testing
    gumbel_temperature_start: float = 1.0
    gumbel_temperature_end: float = 0.1
    concept_dropout_rate: float = 0.1
    min_activation_target: float = 0.01

    # Stage 3: Generation
    concept_embed_dim: int = 1024  # SD-2.x compatibility
    num_residual_tokens: int = 8
    max_tokens: int = 77
    sd_model: str = 'stabilityai/stable-diffusion-2-1'
    gpt2_model: str = 'gpt2'
    lambda_clip_consistency: float = 1.0
    lambda_lpips: float = 0.1
    lambda_hsic: float = 0.1
    lambda_orthogonality_gen: float = 1.0
    guidance_scale: float = 7.5

    # Stage 4: Distillation
    num_prototypes: int = 20  # Reduced for local testing
    l1_budget: float = 10.0
    refinement_lr: float = 0.01
    refinement_max_iters: int = 50  # Reduced for local testing
    samples_per_prototype: int = 3
    quality_threshold_percentile: float = 50.0
    concept_verification_threshold: float = 0.8

    # Training settings
    batch_size: int = 8  # Small for local testing
    learning_rate: float = 1e-4
    num_epochs: int = 5  # Reduced for local testing
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 3
    checkpoint_every: int = 2

    # Evaluation
    eval_batch_size: int = 4
    num_eval_samples: int = 100

    def __post_init__(self):
        """Post-initialization adjustments"""
        # Create directories
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

        # Validate device
        if self.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = 'cpu'
            self.mixed_precision = False

        # Adjust batch size based on available memory
        if self.device == 'cuda':
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            if gpu_memory < 8:  # Less than 8GB
                self.batch_size = min(self.batch_size, 4)
                self.eval_batch_size = min(self.eval_batch_size, 2)

        print(f"Configuration initialized:")
        print(f"  Device: {self.device}")
        print(f"  Development mode: {self.dev_mode}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Dataset: {self.dataset_name}")
        print(f"  Subset size: {self.dev_subset_size}")

def get_kaggle_credentials():
    """Get Kaggle credentials from environment or user input"""
    username = os.getenv('KAGGLE_USERNAME', 'your_kaggle_username')
    key = os.getenv('KAGGLE_KEY', 'your_kaggle_key')
    return {'username': username, 'key': key}

def get_huggingface_token():
    """Get HuggingFace token from environment"""
    return os.getenv('HUGGINGFACE_HUB_TOKEN', 'your_huggingface_token')

def get_wandb_key():
    """Get W&B API key from environment"""
    return os.getenv('WANDB_API_KEY', 'your_wandb_key')