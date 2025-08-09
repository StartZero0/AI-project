#!/usr/bin/env python3
"""
Test script for data pipeline validation with real Flickr30k data
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import torch
from torch.utils.data import DataLoader

from um_cb_dd_plus_plus.utils.config import UMCBDDConfig
from um_cb_dd_plus_plus.utils.logging_utils import setup_logging
from um_cb_dd_plus_plus.data.dataset_loader import DatasetLoader
from um_cb_dd_plus_plus.data.feature_extractor import FeatureExtractor
from um_cb_dd_plus_plus.data.feature_cache import FeatureCache, extract_and_cache_features

def test_data_pipeline():
    """Test the complete data pipeline"""

    # Setup logging
    setup_logging(logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("TESTING UM-CB-DD++ DATA PIPELINE")
    logger.info("="*60)

    # Initialize configuration
    config = UMCBDDConfig()
    config.dev_subset_size = 100  # Small subset for testing

    try:
        # Test 1: Dataset Loading
        logger.info("\n1. Testing Dataset Loading...")
        dataset_loader = DatasetLoader(config)

        # Load Flickr30k dataset
        dataset = dataset_loader.load_dataset('flickr30k', 'train')
        logger.info(f"✓ Dataset loaded successfully: {len(dataset)} samples")

        # Test a few samples
        logger.info("\n2. Testing Sample Loading...")
        dataloader = DataLoader(dataset, batch_size=4, shuffle=False)

        batch = next(iter(dataloader))
        logger.info(f"✓ Batch loaded successfully:")
        logger.info(f"  - Images shape: {batch['image'].shape}")
        logger.info(f"  - Text samples: {len(batch['text'])}")
        logger.info(f"  - Sample texts: {batch['text'][:2]}")

        # Test 3: Feature Extraction
        logger.info("\n3. Testing Feature Extraction...")
        feature_extractor = FeatureExtractor(device=config.device)

        # Extract features from small batch
        vision_features = feature_extractor.extract_vision_features(batch['image'])
        text_features = feature_extractor.extract_text_features(batch['text'])

        logger.info(f"✓ Features extracted successfully:")
        logger.info(f"  - Vision features shape: {vision_features.shape}")
        logger.info(f"  - Text features shape: {text_features.shape}")

        # Test 4: Feature Caching
        logger.info("\n4. Testing Feature Caching...")
        cache = FeatureCache(config.cache_dir)

        # Extract and cache features for small subset
        small_dataset = torch.utils.data.Subset(dataset, list(range(20)))
        vision_feats, text_feats = extract_and_cache_features(
            small_dataset, feature_extractor, cache,
            'flickr30k_test', 'train', batch_size=4
        )

        logger.info(f"✓ Features cached successfully:")
        logger.info(f"  - Cached vision features: {vision_feats.shape}")
        logger.info(f"  - Cached text features: {text_feats.shape}")

        # Test loading from cache
        loaded_vision, loaded_text = cache.load_features('flickr30k_test', 'train')
        assert torch.allclose(vision_feats, loaded_vision), "Vision features don't match!"
        assert torch.allclose(text_feats, loaded_text), "Text features don't match!"
        logger.info("✓ Cache loading verified successfully")

        # Test 5: Feature Statistics
        logger.info("\n5. Computing Feature Statistics...")

        # Compute basic statistics
        vision_mean = vision_feats.mean(dim=0)
        vision_std = vision_feats.std(dim=0)
        text_mean = text_feats.mean(dim=0)
        text_std = text_feats.std(dim=0)

        logger.info(f"✓ Feature statistics computed:")
        logger.info(f"  - Vision features: mean={vision_mean.mean():.4f}, std={vision_std.mean():.4f}")
        logger.info(f"  - Text features: mean={text_mean.mean():.4f}, std={text_std.mean():.4f}")

        # Compute cross-modal similarity
        similarities = torch.cosine_similarity(vision_feats, text_feats, dim=1)
        logger.info(f"  - Cross-modal similarities: mean={similarities.mean():.4f}, std={similarities.std():.4f}")

        logger.info("\n" + "="*60)
        logger.info("✅ DATA PIPELINE TEST COMPLETED SUCCESSFULLY!")
        logger.info("="*60)

        return True

    except Exception as e:
        logger.error(f"\n❌ DATA PIPELINE TEST FAILED: {e}")
        logger.error("="*60)
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_pipeline()
    sys.exit(0 if success else 1)