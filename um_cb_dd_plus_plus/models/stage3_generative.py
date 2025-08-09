"""
Stage 3: Concept-Bottleneck Generative Modeling

Implements concept-conditioned generation using SD-2.1 UNet and GPT-2 with
custom attention processors and prefix tuning.
"""

import logging
from typing import Dict, Tuple, Optional, List, Any
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Conditional imports for diffusers and transformers
try:
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
    from transformers import AutoTokenizer, AutoModel, GPT2LMHeadModel, GPT2Tokenizer
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("diffusers and/or transformers not available. Stage 3 will use mock implementations.")

from .concept_projector import ConceptTokenProjector, orth_residual_penalty
from .attention_processors import ConceptProvider, setup_concept_attention_processors, restore_attention_processors
from ..utils.exceptions import ConvergenceError

logger = logging.getLogger(__name__)

class ConceptBottleneckGenerator:
    """
    Stage 3 trainer for concept-bottleneck generative modeling.

    Conditions SD-2.1 UNet and GPT-2 on concept tokens from Stage 2 gating.
    """

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

        # Model components
        self.vae = None
        self.unet = None
        self.text_encoder = None
        self.tokenizer = None
        self.noise_scheduler = None
        self.gpt2 = None
        self.gpt2_tokenizer = None

        # Concept components
        self.concept_projector = None
        self.concept_provider = None
        self.original_processors = None

        # Training state
        self.current_epoch = 0
        self.current_step = 0
        self.best_loss = float('inf')

        logger.info("ConceptBottleneckGenerator initialized")

    def setup_models(self):
        """Setup SD-2.1 and GPT-2 models"""
        logger.info("Setting up generative models...")

        if not DIFFUSERS_AVAILABLE:
            logger.warning("Using mock models - diffusers/transformers not available")
            self._setup_mock_models()
            return

        try:
            # SD-2.1 components
            model_id = "stabilityai/stable-diffusion-2-1"

            self.vae = AutoencoderKL.from_pretrained(
                model_id, subfolder="vae", torch_dtype=torch.float16
            ).to(self.device)

            self.unet = UNet2DConditionModel.from_pretrained(
                model_id, subfolder="unet", torch_dtype=torch.float16
            ).to(self.device)

            # OpenCLIP text encoder for SD-2.1 (1024-d)
            self.text_encoder = AutoModel.from_pretrained(
                "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
            ).to(self.device).eval()

            self.tokenizer = AutoTokenizer.from_pretrained(
                "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
            )

            # Diffusion scheduler
            self.noise_scheduler = DDPMScheduler.from_pretrained(
                model_id, subfolder="scheduler"
            )

            # GPT-2 for text generation
            self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(self.device).eval()
            self.gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

            # Set pad token for GPT-2
            if self.gpt2_tokenizer.pad_token is None:
                self.gpt2_tokenizer.pad_token = self.gpt2_tokenizer.eos_token

            # Freeze base models
            for param in self.vae.parameters():
                param.requires_grad = False
            for param in self.unet.parameters():
                param.requires_grad = False
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            for param in self.gpt2.parameters():
                param.requires_grad = False

            logger.info("✓ SD-2.1 and GPT-2 models loaded and frozen")

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            logger.warning("Falling back to mock models")
            self._setup_mock_models()

    def _setup_mock_models(self):
        """Setup mock models for testing without diffusers"""
        class MockModel(nn.Module):
            def __init__(self, output_shape, device):
                super().__init__()
                self.output_shape = output_shape
                self._device = device
                self.linear = nn.Linear(1, 1)  # Dummy parameter

            def forward(self, *args, **kwargs):
                # Handle different input types
                if args:
                    if hasattr(args[0], 'shape'):
                        batch_size = args[0].shape[0]
                    else:
                        batch_size = 1
                elif 'input_ids' in kwargs:
                    batch_size = kwargs['input_ids'].shape[0]
                else:
                    batch_size = 1

                output = torch.randn(batch_size, *self.output_shape, device=self._device)

                # Return object with last_hidden_state for text encoder compatibility
                class MockOutput:
                    def __init__(self, tensor):
                        self.last_hidden_state = tensor
                        self.sample = tensor  # For UNet compatibility
                        self.loss = torch.tensor(1.0, device=tensor.device)  # For GPT-2 compatibility

                return MockOutput(output)

        self.vae = MockModel((4, 64, 64), self.device)
        self.unet = MockModel((4, 64, 64), self.device)
        self.text_encoder = MockModel((77, 1024), self.device)
        self.gpt2 = MockModel((50, 50257), self.device)  # vocab_size for GPT-2

        # Mock tokenizers
        class MockTokenizer:
            def __init__(self, device):
                self.pad_token = "<pad>"
                self.eos_token = "<eos>"
                self.bos_token_id = 0
                self.eos_token_id = 1
                self._device = device

            def __call__(self, text, **kwargs):
                batch_size = len(text) if isinstance(text, list) else 1
                return MockTokenizerOutput(torch.randint(0, 1000, (batch_size, 77), device=self._device))

            def encode(self, text, **kwargs):
                return torch.randint(0, 1000, (50,), device=self._device)

            def decode(self, tokens, **kwargs):
                return "mock generated text"

        class MockTokenizerOutput:
            def __init__(self, input_ids):
                self.input_ids = input_ids
                self.attention_mask = torch.ones_like(input_ids)

            def to(self, device):
                self.input_ids = self.input_ids.to(device)
                self.attention_mask = self.attention_mask.to(device)
                return self

            def get(self, key, default=None):
                return getattr(self, key, default)

        self.tokenizer = MockTokenizer(self.device)
        self.gpt2_tokenizer = MockTokenizer(self.device)

        # Mock scheduler
        class MockScheduler:
            def sample_timesteps(self, batch_size, device):
                return torch.randint(0, 1000, (batch_size,), device=device)

            def add_noise(self, original, noise, timesteps):
                return original + 0.1 * noise

        self.noise_scheduler = MockScheduler()

        logger.info("✓ Mock models setup complete")

    def setup_concept_conditioning(self):
        """Setup concept token projector and attention processors"""
        logger.info("Setting up concept conditioning...")

        # Initialize concept projector
        self.concept_projector = ConceptTokenProjector(
            k_main=self.config.num_concepts,
            k_res=self.config.num_residual_concepts,
            d_sd=1024,  # OpenCLIP dimension for SD-2.1
            d_gpt=768   # GPT-2 dimension
        ).to(self.device)

        # Setup concept provider
        self.concept_provider = ConceptProvider()

        # Setup attention processors for UNet
        if DIFFUSERS_AVAILABLE and hasattr(self.unet, 'set_attn_processor'):
            self.original_processors = setup_concept_attention_processors(
                self.unet, self.concept_provider
            )

        logger.info("✓ Concept conditioning setup complete")

    def setup(self):
        """Complete setup of all components"""
        self.setup_models()
        self.setup_concept_conditioning()
        logger.info("Stage 3 setup completed")

    def compute_diffusion_loss(self, images: torch.Tensor, captions: List[str],
                              concept_tokens_sd: torch.Tensor) -> torch.Tensor:
        """
        Compute diffusion loss for image generation.

        Args:
            images: Input images [B, 3, H, W]
            captions: Text captions
            concept_tokens_sd: Concept tokens for SD [B, M+R, 1024]

        Returns:
            loss: Diffusion MSE loss
        """
        batch_size = images.shape[0]

        # Encode images to latent space
        with torch.no_grad():
            if hasattr(self.vae, 'encode'):
                latents = self.vae.encode(images).latent_dist.sample()
                # Apply scaling factor
                scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.18215)
                latents = latents * scaling_factor
            else:
                # Mock VAE
                latents = self.vae(images).sample

        # Sample timesteps and noise
        timesteps = self.noise_scheduler.sample_timesteps(batch_size, device=self.device)
        noise = torch.randn_like(latents)

        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # Encode text
        with torch.no_grad():
            if hasattr(self.tokenizer, '__call__'):
                text_inputs = self.tokenizer(
                    captions, padding=True, truncation=True,
                    return_tensors="pt", max_length=77
                ).to(self.device)

                if hasattr(self.text_encoder, 'text_model'):
                    text_embeddings = self.text_encoder.text_model(**text_inputs).last_hidden_state
                else:
                    # Mock text encoder - pass input_ids directly
                    text_embeddings = self.text_encoder(text_inputs.input_ids).last_hidden_state
            else:
                # Mock text encoder
                text_embeddings = self.text_encoder(torch.randn(batch_size, 1, device=self.device))

        # Set concept tokens for attention processor
        self.concept_provider.set_concept_tokens(concept_tokens_sd)

        # Predict noise
        if hasattr(self.unet, 'forward'):
            noise_pred = self.unet(
                noisy_latents, timesteps,
                encoder_hidden_states=text_embeddings
            ).sample
        else:
            # Mock UNet
            noise_pred = self.unet(noisy_latents).sample

        # Compute MSE loss
        loss = F.mse_loss(noise_pred, noise)

        return loss

    def compute_gpt2_loss(self, captions: List[str], concept_tokens_gpt: torch.Tensor) -> torch.Tensor:
        """
        Compute GPT-2 prefix tuning loss for text generation.

        Args:
            captions: Text captions for teacher forcing
            concept_tokens_gpt: Concept tokens for GPT-2 [B, M+R, 768]

        Returns:
            loss: Cross-entropy loss
        """
        # Tokenize captions
        if hasattr(self.gpt2_tokenizer, 'encode') and not hasattr(self.gpt2_tokenizer, '_device'):
            # Real tokenizer
            encoded = self.gpt2_tokenizer(
                captions, padding=True, truncation=True,
                return_tensors="pt", max_length=50
            ).to(self.device)

            input_ids = encoded['input_ids']
            attention_mask = encoded.get('attention_mask', None)
        else:
            # Mock tokenizer
            encoded = self.gpt2_tokenizer(captions)
            input_ids = encoded.input_ids
            attention_mask = encoded.attention_mask

        # Prepare past key values from concept tokens (prefix tuning)
        batch_size, seq_len, hidden_size = concept_tokens_gpt.shape

        if hasattr(self.gpt2, 'config'):
            num_layers = self.gpt2.config.n_layer
            num_heads = self.gpt2.config.n_head
            head_dim = hidden_size // num_heads
        else:
            # Mock config
            num_layers = 12
            num_heads = 12
            head_dim = hidden_size // num_heads

        # Create past key values for prefix tuning
        past_key_values = []
        for _ in range(num_layers):
            # Each layer needs (key, value) tensors
            # Shape: [B, num_heads, seq_len, head_dim]
            key = concept_tokens_gpt.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            value = concept_tokens_gpt.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            past_key_values.append((key, value))

        # Forward pass with prefix
        if hasattr(self.gpt2, 'forward'):
            outputs = self.gpt2(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                labels=input_ids  # Teacher forcing
            )
            loss = outputs.loss
        else:
            # Mock loss
            logits = self.gpt2(input_ids)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), input_ids.view(-1))

        return loss

    def compute_consistency_losses(self, images: torch.Tensor, captions: List[str]) -> Dict[str, torch.Tensor]:
        """
        Compute CLIP consistency and other auxiliary losses.

        Args:
            images: Input images [B, 3, H, W]
            captions: Text captions

        Returns:
            losses: Dict of auxiliary losses
        """
        losses = {}

        # CLIP consistency (simplified - would need generated images in practice)
        # For now, return zero losses as placeholders
        losses['clip'] = torch.tensor(0.0, device=self.device)
        losses['lpips'] = torch.tensor(0.0, device=self.device)

        return losses

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step.

        Args:
            batch: Training batch with images, captions, and concept data

        Returns:
            metrics: Training metrics
        """
        images = batch['images'].to(self.device)
        captions = batch['captions']
        idx_main = batch['idx_main'].to(self.device)
        w_main = batch['w_main'].to(self.device)
        idx_res = batch['idx_res'].to(self.device)
        w_res = batch['w_res'].to(self.device)

        # Project concept tokens
        (Tm_sd, Tr_sd), (Tm_gpt, Tr_gpt) = self.concept_projector(
            idx_main, w_main, idx_res, w_res
        )

        concept_tokens_sd = torch.cat([Tm_sd, Tr_sd], dim=1)    # [B, M+R, 1024]
        concept_tokens_gpt = torch.cat([Tm_gpt, Tr_gpt], dim=1) # [B, M+R, 768]

        # Compute losses
        diffusion_loss = self.compute_diffusion_loss(images, captions, concept_tokens_sd)
        gpt2_loss = self.compute_gpt2_loss(captions, concept_tokens_gpt)
        consistency_losses = self.compute_consistency_losses(images, captions)

        # Orthogonality regularization
        orth_loss = (
            orth_residual_penalty(self.concept_projector.W_emb_sd, self.concept_projector.W_res_sd) +
            orth_residual_penalty(self.concept_projector.W_emb_gpt, self.concept_projector.W_res_gpt)
        ) / 2

        # Total loss
        total_loss = (
            diffusion_loss +
            self.config.lambda_ce * gpt2_loss +
            self.config.lambda_clip * consistency_losses['clip'] +
            self.config.lambda_lpips * consistency_losses['lpips'] +
            self.config.lambda_orth * orth_loss
        )

        return {
            'total_loss': total_loss.item(),
            'diffusion_loss': diffusion_loss.item(),
            'gpt2_loss': gpt2_loss.item(),
            'clip_loss': consistency_losses['clip'].item(),
            'lpips_loss': consistency_losses['lpips'].item(),
            'orth_loss': orth_loss.item()
        }

    def train(self, dataloader: DataLoader) -> Dict[str, List[float]]:
        """
        Full training loop for Stage 3.

        Args:
            dataloader: Training data loader

        Returns:
            history: Training history
        """
        logger.info("Starting Stage 3 training...")

        # Setup optimizer (only for concept projector)
        optimizer = torch.optim.AdamW(
            self.concept_projector.parameters(),
            lr=self.config.learning_rate,
            weight_decay=1e-2
        )

        # Training history
        history = {
            'total_loss': [],
            'diffusion_loss': [],
            'gpt2_loss': [],
            'clip_loss': [],
            'lpips_loss': [],
            'orth_loss': []
        }

        self.concept_projector.train()

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            epoch_losses = {key: [] for key in history.keys()}

            for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
                optimizer.zero_grad()

                # Training step
                metrics = self.train_step(batch)

                # Backward pass
                loss = torch.tensor(metrics['total_loss'], requires_grad=True)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.concept_projector.parameters(),
                    self.config.gradient_clip_norm
                )

                optimizer.step()
                self.current_step += 1

                # Accumulate metrics
                for key, value in metrics.items():
                    epoch_losses[key].append(value)

            # Log epoch metrics
            epoch_metrics = {key: sum(values) / len(values) for key, values in epoch_losses.items()}

            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}")
            logger.info(f"  Total Loss: {epoch_metrics['total_loss']:.6f}")
            logger.info(f"  Diffusion Loss: {epoch_metrics['diffusion_loss']:.6f}")
            logger.info(f"  GPT-2 Loss: {epoch_metrics['gpt2_loss']:.6f}")
            logger.info(f"  Orthogonality Loss: {epoch_metrics['orth_loss']:.6f}")

            # Update history
            for key, value in epoch_metrics.items():
                history[key].append(value)

            # Save checkpoint
            if (epoch + 1) % self.config.checkpoint_every == 0:
                self.save_checkpoint(f'stage3_epoch_{epoch+1}.pt')

        logger.info("Stage 3 training completed")
        return history

    def generate_image(self, caption: str, idx_main: torch.Tensor, w_main: torch.Tensor,
                      idx_res: torch.Tensor, w_res: torch.Tensor,
                      guidance_scale: float = 7.5, num_inference_steps: int = 50) -> torch.Tensor:
        """
        Generate image with concept conditioning and CFG.

        Args:
            caption: Text prompt
            idx_main: Main concept indices [1, M]
            w_main: Main concept weights [1, M]
            idx_res: Residual concept indices [1, R]
            w_res: Residual concept weights [1, R]
            guidance_scale: CFG guidance scale
            num_inference_steps: Number of denoising steps

        Returns:
            image: Generated image tensor
        """
        self.concept_projector.eval()

        with torch.no_grad():
            # Get UNet dtype and device for proper tensor matching
            unet_dtype = next(self.unet.parameters()).dtype
            unet_device = next(self.unet.parameters()).device

            # Project concept tokens
            (Tm_sd, Tr_sd), _ = self.concept_projector(idx_main, w_main, idx_res, w_res)
            concept_tokens_sd = torch.cat([Tm_sd, Tr_sd], dim=1)  # [1, M+R, 1024]

            # Match concept tokens to UNet dtype/device
            concept_tokens_sd = concept_tokens_sd.to(dtype=unet_dtype, device=unet_device)

            # Encode text with fixed max_length for consistency
            if hasattr(self.tokenizer, '__call__'):
                text_inputs = self.tokenizer(
                    [caption], padding="max_length", truncation=True,
                    return_tensors="pt", max_length=77  # Fixed length for SD-2.1
                ).to(unet_device)

                if hasattr(self.text_encoder, 'text_model'):
                    text_embeddings = self.text_encoder.text_model(**text_inputs).last_hidden_state
                else:
                    text_embeddings = self.text_encoder(text_inputs.input_ids).last_hidden_state

                # Match text embeddings to UNet dtype/device
                text_embeddings = text_embeddings.to(dtype=unet_dtype, device=unet_device)

                print(f"Text embeddings shape: {text_embeddings.shape}")
            else:
                # Mock text encoder
                text_embeddings = torch.randn(1, 77, 1024, device=unet_device, dtype=unet_dtype)

            # Set concept tokens
            self.concept_provider.set_concept_tokens(concept_tokens_sd)

            # Initialize latents with proper dtype/device (48x48 = 384x384 image for faster iteration)
            latents = torch.randn(1, 4, 48, 48, device=unet_device, dtype=unet_dtype)

            # CRITICAL: Proper scheduler initialization
            # Use SD-2.1 recommended steps (20-30 for CPU)
            actual_steps = num_inference_steps  # Use provided steps
            self.scheduler.set_timesteps(actual_steps, device=unet_device)
            latents = latents * self.scheduler.init_noise_sigma

            print(f"Using {self.scheduler.__class__.__name__} with {actual_steps} steps")
            print(f"Scheduler prediction_type: {getattr(self.scheduler.config, 'prediction_type', 'unknown')}")

            # FIXED: Proper CFG denoising loop following diffusers pattern
            # Pre-compute unconditional embeddings once (outside loop)
            if hasattr(self.tokenizer, '__call__'):
                # Create empty prompt with same max_length as conditional
                uncond_inputs = self.tokenizer(
                    [""], padding="max_length", truncation=True,
                    return_tensors="pt", max_length=77  # SD-2.1 standard
                ).to(unet_device)

                if hasattr(self.text_encoder, 'text_model'):
                    uncond_embeddings = self.text_encoder.text_model(**uncond_inputs).last_hidden_state
                else:
                    uncond_embeddings = self.text_encoder(uncond_inputs.input_ids).last_hidden_state

                # Match dtype/device
                uncond_embeddings = uncond_embeddings.to(dtype=unet_dtype, device=unet_device)

                print(f"Unconditional embeddings shape: {uncond_embeddings.shape}")
                print(f"Conditional embeddings shape: {text_embeddings.shape}")
            else:
                # Fallback: zeros with same shape
                uncond_embeddings = torch.zeros_like(text_embeddings)

            # Denoising loop with proper CFG
            for i, timestep in enumerate(self.scheduler.timesteps):
                # a) Scale input for scheduler (CRITICAL: call every step)
                latent_model_input = self.scheduler.scale_model_input(latents, timestep)

                # b) Batch-double for CFG + single UNet forward
                latent_model_input = torch.cat([latent_model_input, latent_model_input], dim=0)

                # Combine embeddings: [unconditional, conditional]
                encoder_hidden_states_cfg = torch.cat([uncond_embeddings, text_embeddings], dim=0)

                # Single forward pass with concept conditioning
                self.concept_provider.enable()

                # Debug: Check inputs before UNet (reduced logging)
                if i % 10 == 0:  # Only log every 10 steps
                    print(f"Step {i}: latent_model_input finite: {torch.isfinite(latent_model_input).all()}")
                    print(f"Step {i}: encoder_hidden_states finite: {torch.isfinite(encoder_hidden_states_cfg).all()}")

                # Use autocast for MPS/CUDA optimization
                device_type = unet_device.type
                if device_type == 'mps':
                    # MPS autocast for Apple GPU
                    with torch.autocast("mps", dtype=torch.float16):
                        noise_pred = self.unet(
                            latent_model_input, timestep,
                            encoder_hidden_states=encoder_hidden_states_cfg
                        ).sample
                elif device_type == 'cuda':
                    # CUDA autocast
                    with torch.autocast("cuda", dtype=torch.float16):
                        noise_pred = self.unet(
                            latent_model_input, timestep,
                            encoder_hidden_states=encoder_hidden_states_cfg
                        ).sample
                else:
                    # CPU - no autocast
                    noise_pred = self.unet(
                        latent_model_input, timestep,
                        encoder_hidden_states=encoder_hidden_states_cfg
                    ).sample

                # Debug: Check UNet output (reduced logging)
                if i % 10 == 0:  # Only log every 10 steps
                    print(f"Step {i}: noise_pred finite: {torch.isfinite(noise_pred).all()}")
                if not torch.isfinite(noise_pred).all():
                    print(f"Step {i}: NaN detected in UNet output!")
                    break

                # c) Split and apply CFG in scheduler's prediction space
                noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                # d) Scheduler step (don't touch dtype/device; don't clamp; don't zero NaNs)
                latents = self.scheduler.step(noise_pred, timestep, latents).prev_sample

            # Decode to image with proper VAE scaling and post-processing
            if hasattr(self.vae, 'decode'):
                with torch.no_grad():
                    # 1) Invert latent scaling before decode
                    scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.18215)

                    # Match latents to VAE dtype/device
                    vae_dtype = next(self.vae.parameters()).dtype
                    vae_device = next(self.vae.parameters()).device
                    latents = latents.to(dtype=vae_dtype, device=vae_device)

                    # Decode with proper scaling
                    image = self.vae.decode(latents / scaling_factor).sample  # [1,3,H,W]

                # 2) Bring from [-1,1] → [0,1] and clamp
                image = (image / 2 + 0.5).clamp(0, 1)

                # 3) Debug: Print diagnostic statistics
                print(f"Latents before decode: mean={latents.mean().item():.4f}, std={latents.std().item():.4f}")
                print(f"Image after decode: mean={image.mean().item():.4f}, std={image.std().item():.4f}")

                # 4) Convert to CPU float32 for NumPy (don't modify NaN - let errors surface)
                image = image.detach().cpu().float()
            else:
                # Mock VAE decode (384x384 for faster iteration)
                image = torch.randn(1, 3, 384, 384, device=unet_device, dtype=unet_dtype)
                image = (image / 2 + 0.5).clamp(0, 1)

            return image

    def generate_text(self, idx_main: torch.Tensor, w_main: torch.Tensor,
                     idx_res: torch.Tensor, w_res: torch.Tensor,
                     max_length: int = 50) -> str:
        """
        Generate text with concept prefix conditioning.

        Args:
            idx_main: Main concept indices [1, M]
            w_main: Main concept weights [1, M]
            idx_res: Residual concept indices [1, R]
            w_res: Residual concept weights [1, R]
            max_length: Maximum generation length

        Returns:
            text: Generated text
        """
        self.concept_projector.eval()

        with torch.no_grad():
            # Project concept tokens for GPT-2
            _, (Tm_gpt, Tr_gpt) = self.concept_projector(idx_main, w_main, idx_res, w_res)
            concept_tokens_gpt = torch.cat([Tm_gpt, Tr_gpt], dim=1)  # [1, M+R, 768]

            # Get GPT-2 device and dtype
            gpt2_device = next(self.gpt2.parameters()).device
            gpt2_dtype = next(self.gpt2.parameters()).dtype

            # Match concept tokens to GPT-2
            concept_tokens_gpt = concept_tokens_gpt.to(device=gpt2_device, dtype=gpt2_dtype)

            # Generate text with proper tokenization
            if hasattr(self.gpt2, 'generate') and hasattr(self.gpt2_tokenizer, 'encode'):
                # Use a simple starter prompt
                starter_text = "A photo of"
                input_encoding = self.gpt2_tokenizer(
                    starter_text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )

                input_ids = input_encoding['input_ids'].to(gpt2_device)
                attention_mask = input_encoding['attention_mask'].to(gpt2_device)

                # Simple generation without complex past_key_values for now
                generated = self.gpt2.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=20,  # Use max_new_tokens instead of max_length
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=self.gpt2_tokenizer.eos_token_id,
                    eos_token_id=self.gpt2_tokenizer.eos_token_id
                )

                text = self.gpt2_tokenizer.decode(generated[0], skip_special_tokens=True)
            else:
                # Mock generation
                text = "Mock generated text with concept conditioning"

            return text

    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'concept_projector_state_dict': self.concept_projector.state_dict(),
            'config': self.config,
            'epoch': self.current_epoch,
            'step': self.current_step,
            'best_loss': self.best_loss
        }

        torch.save(checkpoint, filepath)
        logger.info(f"Stage 3 checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # Setup if not already done
        if self.concept_projector is None:
            self.setup()

        self.concept_projector.load_state_dict(checkpoint['concept_projector_state_dict'])

        # Restore training state
        self.current_epoch = checkpoint['epoch']
        self.current_step = checkpoint['step']
        self.best_loss = checkpoint['best_loss']

        logger.info(f"Stage 3 checkpoint loaded from {filepath}")

    def cleanup(self):
        """Cleanup resources"""
        if self.original_processors is not None and DIFFUSERS_AVAILABLE:
            restore_attention_processors(self.unet, self.original_processors)

        logger.info("Stage 3 cleanup completed")