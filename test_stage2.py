#!/usr/bin/env python3
"""
Test script for Stage 2: Input-Dependent Global Sparse Gating
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np

from um_cb_dd_plus_plus.utils.config import UMCBDDConfig
from um_cb_dd_plus_plus.utils.logging_utils import setup_logging
from um_cb_dd_plus_plus.data.dataset_loader import DatasetLoader
from um_cb_dd_plus_plus.data.feature_extractor import FeatureExtractor
from um_cb_dd_plus_plus.data.feature_cache import FeatureCache, extract_and_cache_features
from um_cb_dd_plus_plus.models.stage2_sparse_gating import SparseGatingTrainer, GateNet, ConceptDropout
from um_cb_dd_plus_plus.models.gumbel_topk import GumbelTopKWithoutReplacement, GumbelTopKSampler
from um_cb_dd_plus_plus.models.global_sparsity import GlobalSparsityRegularizer, TemperatureScheduler

def test_stage2():
    """Test Stage 2 sparse gating"""

    # Setup logging
    setup_logging(logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("TESTING STAGE 2: INPUT-DEPENDENT GLOBAL SPARSE GATING")
    logger.info("="*60)

    # Initialize configuration
    config = UMCBDDConfig()
    config.dev_subset_size = 200  # Small subset for testing
    config.num_epochs = 5  # Quick test
    config.num_concepts = 64  # Reduced for testing
    config.num_residual_concepts = 16
    config.top_k_concepts = 16  # K_cap for training

    try:
        # Step 1: Load cached features from Stage 1
        logger.info("\n1. Loading cached features...")

        cache = FeatureCache(config.cache_dir)

        # Try to load existing features, otherwise extract them
        try:
            train_vision_features, train_text_features = cache.load_features('flickr30k_stage1_test', 'train')
            logger.info(f"✓ Loaded cached features:")
        except FileNotFoundError:
            # Extract features if not cached
            dataset_loader = DatasetLoader(config)
            dataset = dataset_loader.load_dataset('flickr30k', 'train')
            feature_extractor = FeatureExtractor(device=config.device)

            train_vision_features, train_text_features = extract_and_cache_features(
                dataset, feature_extractor, cache,
                'flickr30k_stage1_test', 'train', batch_size=8
            )
            logger.info(f"✓ Extracted and cached features:")

        logger.info(f"  - Vision: {train_vision_features.shape}")
        logger.info(f"  - Text: {train_text_features.shape}")

        # Step 2: Test GateNet module
        logger.info("\n2. Testing GateNet module...")

        feature_dim = train_vision_features.shape[1]
        gatenet = GateNet(d=feature_dim, k=config.num_concepts, k_res=config.num_residual_concepts)

        # Test forward pass
        batch_size = 16
        v_w_batch = train_vision_features[:batch_size]
        t_w_batch = train_text_features[:batch_size]

        logits_main, logits_res = gatenet(v_w_batch, t_w_batch)

        logger.info(f"✓ GateNet forward pass successful:")
        logger.info(f"  - Main logits: {logits_main.shape}")
        logger.info(f"  - Residual logits: {logits_res.shape}")

        # Step 3: Test Gumbel-Top-K without replacement
        logger.info("\n3. Testing Gumbel-Top-K without replacement...")

        gumbel_topk = GumbelTopKWithoutReplacement(straight_through=True)
        k_cap = config.top_k_concepts
        tau = 0.5

        soft_one_hot, hard_indices = gumbel_topk(logits_main, k_cap, tau)

        logger.info(f"✓ Gumbel-Top-K successful:")
        logger.info(f"  - Soft assignments: {soft_one_hot.shape}")
        logger.info(f"  - Hard indices: {hard_indices.shape}")

        # Critical assertion: no duplicates
        no_duplicates = GumbelTopKSampler.validate_no_duplicates(hard_indices)
        assert no_duplicates, "Found duplicates in Top-K selection!"
        logger.info("✓ No duplicates assertion passed!")

        # Test effective sparsity
        effective_k = GumbelTopKSampler.compute_effective_sparsity(soft_one_hot)
        logger.info(f"  - Effective K: {effective_k.mean():.2f} ± {effective_k.std():.2f}")

        # Step 4: Test gradient flow (straight-through estimator)
        logger.info("\n4. Testing gradient flow...")

        test_logits = torch.randn(8, config.num_concepts, requires_grad=True)
        has_gradients = GumbelTopKSampler.test_gradient_flow(test_logits, gumbel_topk, k_cap, tau)
        assert has_gradients, "Gradients not flowing through straight-through estimator!"
        logger.info("✓ Gradient flow assertion passed!")

        # Step 5: Test Global Sparsity Regularizer
        logger.info("\n5. Testing Global Sparsity Regularizer...")

        global_reg = GlobalSparsityRegularizer(
            k=config.num_concepts,
            ema_decay=config.ema_decay,
            l1=config.lambda_elastic_l1,
            l2=config.lambda_elastic_l2,
            min_rate=config.min_activation_target
        )

        # Test with sigmoid probabilities
        probs = torch.sigmoid(logits_main)
        reg_loss = global_reg(probs)

        logger.info(f"✓ Global regularizer successful:")
        logger.info(f"  - Regularization loss: {reg_loss.item():.6f}")

        # Test vocabulary tracking
        vocab_size = global_reg.get_vocabulary_size()
        stats = global_reg.get_statistics()

        logger.info(f"  - Vocabulary size: {vocab_size}")
        logger.info(f"  - Mean activation: {stats['mean_activation']:.4f}")

        # Step 6: Test Temperature Scheduler
        logger.info("\n6. Testing Temperature Scheduler...")

        temp_scheduler = TemperatureScheduler(tau_max=1.0, tau_min=0.1, total_steps=100)

        # Test schedule
        temps = [temp_scheduler.get_temperature(step) for step in [0, 25, 50, 75, 100]]
        logger.info(f"✓ Temperature schedule: {[f'{t:.3f}' for t in temps]}")

        assert temps[0] == 1.0, "Initial temperature should be 1.0"
        assert temps[-1] == 0.1, "Final temperature should be 0.1"
        assert all(temps[i] >= temps[i+1] for i in range(len(temps)-1)), "Temperature should decrease monotonically"
        logger.info("✓ Temperature schedule assertions passed!")

        # Step 7: Test complete training pipeline
        logger.info("\n7. Testing complete training pipeline...")

        trainer = SparseGatingTrainer(config)
        trainer.setup(feature_dim)

        # Split data for validation
        split_idx = len(train_vision_features) // 2
        val_vision_features = train_vision_features[split_idx:]
        val_text_features = train_text_features[split_idx:]
        train_vision_features = train_vision_features[:split_idx]
        train_text_features = train_text_features[:split_idx]

        # Train for a few epochs
        history = trainer.train(
            train_vision_features, train_text_features,
            val_vision_features, val_text_features
        )

        logger.info(f"✓ Training completed:")
        logger.info(f"  - Epochs trained: {len(history['train_loss'])}")
        logger.info(f"  - Final train loss: {history['train_loss'][-1]:.6f}")
        logger.info(f"  - Final val loss: {history['val_loss'][-1]:.6f}")
        logger.info(f"  - Final effective K: {history['effective_k'][-1]:.2f}")
        logger.info(f"  - Final vocab size: {history['vocab_size'][-1]}")

        # Critical assertions for Stage 2
        final_effective_k = history['effective_k'][-1]
        final_vocab_size = history['vocab_size'][-1]

        # Per-sample sparsity: expect 10-16 active concepts
        assert 8 <= final_effective_k <= 20, f"Effective K out of range: {final_effective_k} (expected 8-20)"

        # Global vocabulary: expect 32-64 concepts used
        assert 20 <= final_vocab_size <= 80, f"Vocab size out of range: {final_vocab_size} (expected 20-80)"

        logger.info("✓ All Stage 2 assertions passed!")

        # Step 8: Test concept token adapter (Stage 3 interface)
        logger.info("\n8. Testing concept token adapter...")

        from um_cb_dd_plus_plus.models.stage2_sparse_gating import concept_token_adapter

        idx, weights = concept_token_adapter(
            trainer.gatenet, val_vision_features[:8], val_text_features[:8],
            top_m=16, kappa=1.0
        )

        logger.info(f"✓ Concept token adapter successful:")
        logger.info(f"  - Indices: {idx.shape}")
        logger.info(f"  - Weights: {weights.shape}")
        logger.info(f"  - Weight range: [{weights.min():.3f}, {weights.max():.3f}]")

        # Step 9: Test checkpoint functionality
        logger.info("\n9. Testing checkpoint functionality...")

        checkpoint_path = "stage2_test_checkpoint.pt"
        trainer.save_checkpoint(checkpoint_path)

        # Create new trainer and load checkpoint
        new_trainer = SparseGatingTrainer(config)
        new_trainer.load_checkpoint(checkpoint_path)

        logger.info("✓ Checkpoint save/load successful")

        # Clean up
        Path(checkpoint_path).unlink(missing_ok=True)

        logger.info("\n" + "="*60)
        logger.info("✅ STAGE 2 TEST COMPLETED SUCCESSFULLY!")
        logger.info("="*60)

        # Return results for further analysis
        return {
            'trainer': trainer,
            'history': history,
            'final_metrics': {
                'effective_k': final_effective_k,
                'vocab_size': final_vocab_size,
                'temperature': history['temperature'][-1]
            }
        }

    except Exception as e:
        logger.error(f"\n❌ STAGE 2 TEST FAILED: {e}")
        logger.error("="*60)
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = test_stage2()
    sys.exit(0 if results is not None else 1)