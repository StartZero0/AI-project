#!/usr/bin/env python3
"""
Debug script to isolate NaN issue in SD-2.1 generation
"""

import torch
import sys
import os
sys.path.append('.')

# Import our modules
from um_cb_dd_plus_plus.models.stage3_generative import ConceptBottleneckGenerator
from um_cb_dd_plus_plus.models.attention_processors import ConceptProvider

try:
    from diffusers import AutoencoderKL, UNet2DConditionModel, DPMSolverMultistepScheduler
    from transformers import AutoTokenizer, CLIPTextModel
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False
    print("Models not available")
    exit(1)

def debug_sd21_generation():
    """Debug SD-2.1 generation step by step"""
    
    device = torch.device("cpu")
    dtype = torch.float16  # Try fp16 even on CPU to prevent overflow
    
    print("Loading SD-2.1 models...")
    model_id = "stabilityai/stable-diffusion-2-1"
    
    # Load models
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    scheduler = DPMSolverMultistepScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    print(f"Scheduler prediction_type: {scheduler.config.prediction_type}")
    
    # Move to device
    vae = vae.to(device)
    unet = unet.to(device)
    text_encoder = text_encoder.to(device)

    # CRITICAL: Try to enable attention optimizations to prevent NaN
    try:
        # Try different method names for attention slicing
        if hasattr(unet, 'enable_attention_slicing'):
            unet.enable_attention_slicing(1)
            print("✓ Enabled attention slicing")
        elif hasattr(unet, 'set_attention_slice'):
            unet.set_attention_slice(1)
            print("✓ Set attention slice")
        else:
            print("✓ No attention slicing available")
    except Exception as e:
        print(f"✓ Attention slicing failed: {e}")

    # Try memory efficient attention
    try:
        if hasattr(unet, 'enable_xformers_memory_efficient_attention'):
            unet.enable_xformers_memory_efficient_attention()
            print("✓ Enabled xformers attention")
    except Exception as e:
        print(f"✓ xformers not available: {e}")
    
    # Test 1: Basic SD-2.1 generation without concepts
    print("\n=== Test 1: Basic SD-2.1 generation ===")
    
    prompt = "A photo of a cat"
    
    # Tokenize
    text_inputs = tokenizer(
        [prompt], padding="max_length", truncation=True,
        return_tensors="pt", max_length=77
    ).to(device)
    
    # Encode text
    text_embeddings = text_encoder(**text_inputs).last_hidden_state
    print(f"Text embeddings shape: {text_embeddings.shape}")
    print(f"Text embeddings finite: {torch.isfinite(text_embeddings).all()}")
    
    # Create unconditional embeddings
    uncond_inputs = tokenizer(
        [""], padding="max_length", truncation=True,
        return_tensors="pt", max_length=77
    ).to(device)
    uncond_embeddings = text_encoder(**uncond_inputs).last_hidden_state
    print(f"Uncond embeddings shape: {uncond_embeddings.shape}")
    print(f"Uncond embeddings finite: {torch.isfinite(uncond_embeddings).all()}")
    
    # Initialize latents
    latents = torch.randn((1, 4, 64, 64), device=device, dtype=dtype)
    
    # Set up scheduler
    num_steps = 5  # Just a few steps for debugging
    scheduler.set_timesteps(num_steps, device=device)
    latents = latents * scheduler.init_noise_sigma
    
    print(f"Initial latents finite: {torch.isfinite(latents).all()}")
    print(f"Initial latents shape: {latents.shape}")
    
    # Denoising loop - try lower guidance scale to prevent overflow
    guidance_scale = 1.0  # Start with no guidance to isolate issue
    
    for i, timestep in enumerate(scheduler.timesteps):
        print(f"\n--- Step {i} ---")
        
        # Scale input
        latent_model_input = scheduler.scale_model_input(latents, timestep)
        print(f"Scaled input finite: {torch.isfinite(latent_model_input).all()}")
        
        # Test: Single batch inference (no CFG) to isolate issue
        print(f"Single input shape: {latent_model_input.shape}")
        print(f"Single encoder shape: {text_embeddings.shape}")
        print(f"Single input finite: {torch.isfinite(latent_model_input).all()}")
        print(f"Single encoder finite: {torch.isfinite(text_embeddings).all()}")

        # UNet forward - single batch only
        with torch.no_grad():
            noise_pred = unet(
                latent_model_input, timestep,
                encoder_hidden_states=text_embeddings
            ).sample

        print(f"Noise pred shape: {noise_pred.shape}")
        print(f"Noise pred finite: {torch.isfinite(noise_pred).all()}")

        if not torch.isfinite(noise_pred).all():
            print("NaN detected in UNet output!")
            print(f"Noise pred stats: mean={noise_pred.mean()}, std={noise_pred.std()}")
            print(f"Noise pred min/max: {noise_pred.min()}/{noise_pred.max()}")

            # Check individual components
            print("Checking UNet internals...")
            break

        # No CFG for now - just use the prediction directly
        
        print(f"Final noise pred finite: {torch.isfinite(noise_pred).all()}")
        
        # Scheduler step
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample
        
        print(f"Updated latents finite: {torch.isfinite(latents).all()}")
        if not torch.isfinite(latents).all():
            print("NaN detected in latents after scheduler step!")
            print(f"Latents stats: mean={latents.mean()}, std={latents.std()}")
            break
    
    print(f"\nFinal latents finite: {torch.isfinite(latents).all()}")
    print(f"Final latents stats: mean={latents.mean()}, std={latents.std()}")
    
    # VAE decode
    scaling_factor = getattr(vae.config, 'scaling_factor', 0.18215)
    with torch.no_grad():
        image = vae.decode(latents / scaling_factor).sample
    
    print(f"Image finite: {torch.isfinite(image).all()}")
    print(f"Image stats: mean={image.mean()}, std={image.std()}")
    
    return image

if __name__ == "__main__":
    debug_sd21_generation()
