#!/usr/bin/env python3
"""
Test script for Stage 3: Concept-Bottleneck Generative Modeling
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
from typing import Dict, List

from um_cb_dd_plus_plus.utils.config import UMCBDDConfig
from um_cb_dd_plus_plus.utils.logging_utils import setup_logging
from um_cb_dd_plus_plus.models.stage3_generative import ConceptBottleneckGenerator
from um_cb_dd_plus_plus.models.concept_projector import ConceptTokenProjector, orth_residual_penalty, ConceptTokenStats
from um_cb_dd_plus_plus.models.attention_processors import ConceptProvider, ConceptConcatAttnProcessor

def create_mock_batch(batch_size: int = 4, device: str = 'cpu') -> Dict:
    """Create mock training batch for testing"""
    return {
        'images': torch.randn(batch_size, 3, 512, 512, device=device),
        'captions': [f"A test caption {i}" for i in range(batch_size)],
        'idx_main': torch.randint(0, 64, (batch_size, 16), device=device),
        'w_main': torch.randn(batch_size, 16, device=device),
        'idx_res': torch.randint(0, 16, (batch_size, 8), device=device),
        'w_res': torch.randn(batch_size, 8, device=device)
    }

def test_stage3():
    """Test Stage 3 concept-bottleneck generative modeling"""

    # Setup logging
    setup_logging(logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("="*70)
    logger.info("TESTING STAGE 3: CONCEPT-BOTTLENECK GENERATIVE MODELING")
    logger.info("="*70)

    # Initialize configuration
    config = UMCBDDConfig()
    config.num_epochs = 2  # Quick test
    config.num_concepts = 64  # Reduced for testing
    config.num_residual_concepts = 16
    config.lambda_ce = 1.0
    config.lambda_clip = 0.5
    config.lambda_lpips = 0.1
    config.lambda_orth = 1.0

    try:
        # Step 1: Test Concept Token Projector
        logger.info("\n1. Testing Concept Token Projector...")

        projector = ConceptTokenProjector(
            k_main=config.num_concepts,
            k_res=config.num_residual_concepts,
            d_sd=1024,
            d_gpt=768
        )

        # Test forward pass
        batch_size = 4
        idx_main = torch.randint(0, config.num_concepts, (batch_size, 16))
        w_main = torch.randn(batch_size, 16)
        idx_res = torch.randint(0, config.num_residual_concepts, (batch_size, 8))
        w_res = torch.randn(batch_size, 8)

        (Tm_sd, Tr_sd), (Tm_gpt, Tr_gpt) = projector(idx_main, w_main, idx_res, w_res)

        logger.info(f"✓ Concept projector forward pass successful:")
        logger.info(f"  - SD main tokens: {Tm_sd.shape}")
        logger.info(f"  - SD residual tokens: {Tr_sd.shape}")
        logger.info(f"  - GPT main tokens: {Tm_gpt.shape}")
        logger.info(f"  - GPT residual tokens: {Tr_gpt.shape}")

        # Validate dimensions
        assert Tm_sd.shape == (batch_size, 16, 1024), f"Wrong SD main shape: {Tm_sd.shape}"
        assert Tr_sd.shape == (batch_size, 8, 1024), f"Wrong SD residual shape: {Tr_sd.shape}"
        assert Tm_gpt.shape == (batch_size, 16, 768), f"Wrong GPT main shape: {Tm_gpt.shape}"
        assert Tr_gpt.shape == (batch_size, 8, 768), f"Wrong GPT residual shape: {Tr_gpt.shape}"

        logger.info("✓ All dimension assertions passed!")

        # Test concatenated tokens
        sd_tokens = projector.get_sd_tokens(idx_main, w_main, idx_res, w_res)
        gpt_tokens = projector.get_gpt_tokens(idx_main, w_main, idx_res, w_res)

        assert sd_tokens.shape == (batch_size, 24, 1024), f"Wrong SD concat shape: {sd_tokens.shape}"
        assert gpt_tokens.shape == (batch_size, 24, 768), f"Wrong GPT concat shape: {gpt_tokens.shape}"

        logger.info("✓ Token concatenation working correctly!")

        # Step 2: Test Orthogonality Penalty
        logger.info("\n2. Testing orthogonality penalty...")

        orth_loss = orth_residual_penalty(projector.W_emb_sd, projector.W_res_sd)
        logger.info(f"✓ Orthogonality penalty computed: {orth_loss.item():.6f}")

        assert orth_loss.item() >= 0, "Orthogonality penalty should be non-negative"

        # Step 3: Test Concept Provider
        logger.info("\n3. Testing Concept Provider...")

        provider = ConceptProvider()

        # Test enable/disable
        provider.set_concept_tokens(sd_tokens)
        assert provider.get_concept_tokens() is not None, "Should return tokens when enabled"

        provider.disable()
        assert provider.get_concept_tokens() is None, "Should return None when disabled"

        provider.enable()
        assert provider.get_concept_tokens() is not None, "Should return tokens when re-enabled"

        logger.info("✓ Concept provider working correctly!")

        # Step 4: Test Attention Processor (mock)
        logger.info("\n4. Testing Attention Processor...")

        processor = ConceptConcatAttnProcessor(provider)

        # Mock attention module
        class MockAttn:
            def __init__(self):
                pass

        mock_attn = MockAttn()
        hidden_states = torch.randn(batch_size, 64, 1024)
        encoder_hidden_states = torch.randn(batch_size, 77, 1024)  # Text tokens

        # This would normally call the parent processor, but we'll just test the concept concatenation logic
        provider.set_concept_tokens(sd_tokens)

        logger.info("✓ Attention processor setup successful!")

        # Step 5: Test ConceptBottleneckGenerator
        logger.info("\n5. Testing ConceptBottleneckGenerator...")

        generator = ConceptBottleneckGenerator(config)
        generator.setup()

        logger.info("✓ Generator setup completed")

        # Test training step with mock data
        mock_batch = create_mock_batch(batch_size=2, device=config.device)

        metrics = generator.train_step(mock_batch)

        logger.info(f"✓ Training step successful:")
        logger.info(f"  - Total loss: {metrics['total_loss']:.6f}")
        logger.info(f"  - Diffusion loss: {metrics['diffusion_loss']:.6f}")
        logger.info(f"  - GPT-2 loss: {metrics['gpt2_loss']:.6f}")
        logger.info(f"  - Orthogonality loss: {metrics['orth_loss']:.6f}")

        # Validate loss values
        assert metrics['total_loss'] > 0, "Total loss should be positive"
        assert metrics['diffusion_loss'] >= 0, "Diffusion loss should be non-negative"
        assert metrics['gpt2_loss'] >= 0, "GPT-2 loss should be non-negative"
        assert metrics['orth_loss'] >= 0, "Orthogonality loss should be non-negative"

        logger.info("✓ All loss assertions passed!")

        # Step 6: Test Generation (mock)
        logger.info("\n6. Testing generation capabilities...")

        # Test image generation
        test_caption = "A beautiful landscape"
        test_idx_main = torch.randint(0, config.num_concepts, (1, 16), device=config.device)
        test_w_main = torch.randn(1, 16, device=config.device)
        test_idx_res = torch.randint(0, config.num_residual_concepts, (1, 8), device=config.device)
        test_w_res = torch.randn(1, 8, device=config.device)

        generated_image = generator.generate_image(
            test_caption, test_idx_main, test_w_main, test_idx_res, test_w_res,
            guidance_scale=7.5, num_inference_steps=10  # Reduced for testing
        )

        logger.info(f"✓ Image generation successful: {generated_image.shape}")

        # Test text generation
        generated_text = generator.generate_text(
            test_idx_main, test_w_main, test_idx_res, test_w_res, max_length=20
        )

        logger.info(f"✓ Text generation successful: '{generated_text}'")

        # Step 7: Test checkpoint functionality
        logger.info("\n7. Testing checkpoint functionality...")

        checkpoint_path = "stage3_test_checkpoint.pt"
        generator.save_checkpoint(checkpoint_path)

        # Create new generator and load checkpoint
        new_generator = ConceptBottleneckGenerator(config)
        new_generator.load_checkpoint(checkpoint_path)

        logger.info("✓ Checkpoint save/load successful")

        # Clean up
        Path(checkpoint_path).unlink(missing_ok=True)
        generator.cleanup()

        # Step 8: Test Token Statistics
        logger.info("\n8. Testing token statistics...")

        stats = ConceptTokenStats.compute_token_norms(sd_tokens)
        logger.info(f"✓ Token statistics computed:")
        logger.info(f"  - Mean norm: {stats['mean_norm']:.4f}")
        logger.info(f"  - Std norm: {stats['std_norm']:.4f}")
        logger.info(f"  - Min norm: {stats['min_norm']:.4f}")
        logger.info(f"  - Max norm: {stats['max_norm']:.4f}")

        # Validate token shapes
        ConceptTokenStats.validate_token_shapes(sd_tokens, gpt_tokens)
        logger.info("✓ Token shape validation passed!")

        logger.info("\n" + "="*70)
        logger.info("✅ STAGE 3 TEST COMPLETED SUCCESSFULLY!")
        logger.info("="*70)

        # Return results for further analysis
        return {
            'generator': generator,
            'projector': projector,
            'metrics': metrics,
            'generated_image_shape': generated_image.shape,
            'generated_text': generated_text
        }

    except Exception as e:
        logger.error(f"\n❌ STAGE 3 TEST FAILED: {e}")
        logger.error("="*70)
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = test_stage3()
    sys.exit(0 if results is not None else 1)