"""
Production-grade SD-2.1 generation loop for MPS with proper CFG and v-prediction.

Best-practice implementation following diffusers' scheduler/CFG recipe with:
- v-prediction, timesteps, scaling, 0.18215
- fp16 on MPS, attention slicing
- Proper CFG with uncond/cond concatenation
"""

import torch
import os
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def setup_sd21_for_mps(unet, vae, text_encoder, scheduler):
    """
    Setup SD-2.1 components for optimal MPS performance.
    
    Args:
        unet: UNet model
        vae: VAE model  
        text_encoder: Text encoder
        scheduler: Diffusion scheduler
        
    Returns:
        Configured models on MPS with fp16
    """
    # Set MPS fallback environment
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    # Use fp16 on MPS for performance
    pipe_dtype = torch.float16
    device = "mps"
    
    # Move models to MPS with fp16
    unet = unet.to(device, pipe_dtype)
    vae = vae.to(device, pipe_dtype)
    text_encoder = text_encoder.to(device, pipe_dtype)
    
    # Enable attention slicing for memory efficiency (if available)
    if hasattr(unet, 'enable_attention_slicing'):
        unet.enable_attention_slicing("auto")
    elif hasattr(unet, 'set_attention_slice'):
        unet.set_attention_slice("auto")
    
    logger.info(f"✓ SD-2.1 models configured for MPS with {pipe_dtype}")
    
    return unet, vae, text_encoder


@torch.no_grad()
def generate_image_sd21(
    unet, vae, scheduler, 
    cond_embeddings: torch.Tensor,
    uncond_embeddings: torch.Tensor,
    height: int = 256,
    width: int = 256,
    num_inference_steps: int = 10,
    guidance_scale: float = 7.5,
    device: str = "mps"
) -> torch.Tensor:
    """
    Production-grade SD-2.1 image generation with proper CFG and v-prediction.
    
    Args:
        unet: UNet model on MPS
        vae: VAE model on MPS
        scheduler: Diffusion scheduler (DPMSolverMultistepScheduler recommended)
        cond_embeddings: Conditional text embeddings [1, 77, 1024]
        uncond_embeddings: Unconditional embeddings [1, 77, 1024]
        height: Image height (default: 256 for fast testing)
        width: Image width (default: 256 for fast testing)
        num_inference_steps: Number of denoising steps (default: 10 for fast)
        guidance_scale: CFG guidance scale (default: 7.5)
        device: Target device (default: "mps")
        
    Returns:
        Generated image tensor [1, 3, H, W] in range [-1, 1]
    """
    pipe_dtype = torch.float16
    
    # Ensure embeddings are on correct device/dtype
    cond_embeddings = cond_embeddings.to(device, pipe_dtype)
    uncond_embeddings = uncond_embeddings.to(device, pipe_dtype)
    
    # Concatenate for CFG (uncond first, then cond)
    encoder_hidden_states = torch.cat([uncond_embeddings, cond_embeddings], dim=0)  # [2, 77, 1024]
    
    # Set timesteps
    scheduler.set_timesteps(num_inference_steps, device=device)
    
    # Initialize latents
    latent_shape = (1, 4, height // 8, width // 8)
    latents = torch.randn(latent_shape, device=device, dtype=pipe_dtype)
    latents = latents * scheduler.init_noise_sigma
    
    logger.info(f"Starting SD-2.1 generation: {height}x{width}, {num_inference_steps} steps, CFG={guidance_scale}")
    
    # Denoising loop
    for i, t in enumerate(scheduler.timesteps):
        # Expand latents for CFG
        latent_model_input = torch.cat([latents] * 2, dim=0)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)
        
        # Predict noise
        with torch.autocast(device_type="mps", dtype=pipe_dtype):
            noise_pred = unet(
                latent_model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False
            )[0]
        
        # Split predictions for CFG
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        
        # Apply classifier-free guidance
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        
        # Scheduler step
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        
        if i % 5 == 0:
            logger.debug(f"Denoising step {i+1}/{num_inference_steps}")
    
    # Decode latents to image
    # Use proper scaling factor for SD-2.1
    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    
    with torch.autocast(device_type="mps", dtype=pipe_dtype):
        image = vae.decode(latents / scaling_factor, return_dict=False)[0]
    
    logger.info("✓ SD-2.1 generation completed")
    
    return image


def smoke_test_sd21_text_only(unet, vae, text_encoder, scheduler, tokenizer, device="mps"):
    """
    Fast smoke test: 256x256, 10 steps, text-only (no concept tokens).
    
    This MUST produce a non-brown, structured image in < 30s on M3 Max (MPS).
    If this fails, the SD-2.1 setup has issues before concept conditioning.
    
    Args:
        unet, vae, text_encoder: SD-2.1 models
        scheduler: Diffusion scheduler
        tokenizer: Text tokenizer
        device: Target device
        
    Returns:
        Generated image tensor
    """
    prompt = "a photo of a golden retriever running on green grass, high detail"
    
    logger.info(f"🧪 Smoke test: text-only generation with prompt: '{prompt}'")
    
    # Tokenize and encode (use attention_mask and get token-level hidden states)
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with torch.no_grad():
        out = text_encoder(**text_inputs, return_dict=True)
        # SD-2.x expects per-token hidden states of shape [B, 77, 1024]
        cond_embeddings = out.last_hidden_state

    # Unconditional embeddings
    uncond_inputs = tokenizer(
        "",
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )
    uncond_inputs = {k: v.to(device) for k, v in uncond_inputs.items()}

    with torch.no_grad():
        out_un = text_encoder(**uncond_inputs, return_dict=True)
        uncond_embeddings = out_un.last_hidden_state
    
    # Generate
    image = generate_image_sd21(
        unet, vae, scheduler,
        cond_embeddings, uncond_embeddings,
        height=256, width=256, num_inference_steps=10,
        guidance_scale=7.5, device=device
    )
    
    logger.info("✓ Smoke test completed - check for non-brown, structured output")
    
    return image
