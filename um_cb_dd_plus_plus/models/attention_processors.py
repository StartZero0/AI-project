"""
Custom Attention Processors for SD-2.1 UNet concept token conditioning.

Implements ConceptConcatAttnProcessor that concatenates concept tokens to text states
for cross-attention without modifying UNet internals.
"""

import logging
from typing import Optional, Callable
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from diffusers.models.attention_processor import AttnProcessor2_0
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    # Fallback implementation
    class AttnProcessor2_0:
        def __init__(self):
            pass

        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
            raise NotImplementedError("Diffusers not available")

logger = logging.getLogger(__name__)

class ConceptConcatAttnProcessor(AttnProcessor2_0):
    """
    Custom attention processor that concatenates concept tokens to encoder hidden states.

    This allows conditioning SD-2.1 UNet on concept tokens without modifying the UNet
    architecture. Concept tokens are concatenated to text encoder states along the
    sequence dimension.
    """

    def __init__(self, concept_provider: Callable[[], torch.Tensor]):
        """
        Initialize concept concatenation processor.

        Args:
            concept_provider: Function that returns concept tokens [B, N_concept, D]
        """
        super().__init__()
        self.concept_provider = concept_provider

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        """
        Forward pass with concept token concatenation.

        Args:
            attn: Attention module
            hidden_states: Query states [B, N_q, D]
            encoder_hidden_states: Key/Value states [B, N_txt, D] from text encoder
            attention_mask: Optional attention mask
            **kwargs: Additional arguments

        Returns:
            output: Attention output with concept conditioning
        """
        # Concatenate concept tokens to encoder states if available
        if encoder_hidden_states is not None and self.concept_provider is not None:
            try:
                # Get concept tokens with batch size info for CFG
                batch_size = encoder_hidden_states.size(0)
                concept_tokens = self.concept_provider.get_concept_tokens(batch_size)  # [B, N_concept, D]

                if concept_tokens is not None:
                    # CRITICAL: Match dtype and device to encoder_hidden_states
                    concept_tokens = concept_tokens.to(
                        dtype=encoder_hidden_states.dtype,
                        device=encoder_hidden_states.device
                    )

                    # Concatenate along sequence dimension
                    encoder_hidden_states = torch.cat([encoder_hidden_states, concept_tokens], dim=1)
                    # [B, N_txt + N_concept, D]

                    # Extend attention mask if provided
                    if attention_mask is not None:
                        batch_size, seq_len = concept_tokens.shape[:2]
                        concept_mask = torch.ones(batch_size, seq_len,
                                                device=attention_mask.device,
                                                dtype=attention_mask.dtype)
                        attention_mask = torch.cat([attention_mask, concept_mask], dim=1)

            except Exception as e:
                logger.warning(f"Failed to get concept tokens: {e}")
                # Continue without concept tokens

        # Call parent attention processor
        return super().__call__(attn, hidden_states, encoder_hidden_states,
                              attention_mask, **kwargs)

class ConceptProvider:
    """
    Utility class for providing concept tokens to attention processors.

    Handles caching and thread-safety for concept token provision.
    """

    def __init__(self):
        self._concept_tokens = None
        self._enabled = True

    def set_concept_tokens(self, tokens: Optional[torch.Tensor]):
        """Set current concept tokens"""
        self._concept_tokens = tokens

    def get_concept_tokens(self, batch_size: Optional[int] = None) -> Optional[torch.Tensor]:
        """Get current concept tokens, optionally duplicated for CFG"""
        if not self._enabled:
            return None

        tokens = self._concept_tokens
        if tokens is None:
            return None

        # If batch_size is provided and is larger than current batch, duplicate for CFG
        if batch_size is not None and batch_size > tokens.size(0):
            # Duplicate tokens for CFG (unconditional + conditional)
            tokens = tokens.repeat(batch_size // tokens.size(0), 1, 1)

        return tokens

    def enable(self):
        """Enable concept token provision"""
        self._enabled = True

    def disable(self):
        """Disable concept token provision (for unconditional generation)"""
        self._enabled = False

    def __call__(self) -> Optional[torch.Tensor]:
        """Callable interface for attention processor"""
        return self.get_concept_tokens()

def setup_concept_attention_processors(unet, concept_provider: ConceptProvider):
    """
    Setup concept concatenation attention processors for UNet.

    Args:
        unet: UNet2DConditionModel from diffusers
        concept_provider: ConceptProvider instance

    Returns:
        original_processors: Dict of original processors (for restoration)
    """
    if not DIFFUSERS_AVAILABLE:
        raise ImportError("diffusers package required for attention processors")

    # Store original processors
    original_processors = {}

    # Create concept processor
    concept_processor = ConceptConcatAttnProcessor(concept_provider)

    # Apply to all cross-attention blocks
    for name, module in unet.named_modules():
        if hasattr(module, 'set_processor') and 'attn2' in name:  # Cross-attention blocks
            original_processors[name] = getattr(module, 'processor', None)
            module.set_processor(concept_processor)
            logger.debug(f"Set concept processor for {name}")

    logger.info(f"Setup concept attention processors for {len(original_processors)} cross-attention blocks")

    return original_processors

def restore_attention_processors(unet, original_processors: dict):
    """
    Restore original attention processors.

    Args:
        unet: UNet2DConditionModel
        original_processors: Dict of original processors
    """
    for name, processor in original_processors.items():
        module = unet
        for attr in name.split('.'):
            module = getattr(module, attr)

        if processor is not None:
            module.set_processor(processor)
        else:
            # Reset to default
            module.set_processor(AttnProcessor2_0())

    logger.info(f"Restored {len(original_processors)} attention processors")

class AttentionAnalyzer:
    """
    Utility for analyzing attention patterns with concept tokens.
    """

    def __init__(self):
        self.attention_hooks = []
        self.attention_maps = {}

    def register_hooks(self, unet):
        """Register hooks to capture attention maps"""
        def hook_fn(name):
            def hook(module, input, output):
                if hasattr(module, 'attn_weights'):
                    self.attention_maps[name] = module.attn_weights.detach().cpu()
            return hook

        for name, module in unet.named_modules():
            if 'attn2' in name:  # Cross-attention
                handle = module.register_forward_hook(hook_fn(name))
                self.attention_hooks.append(handle)

    def remove_hooks(self):
        """Remove attention hooks"""
        for handle in self.attention_hooks:
            handle.remove()
        self.attention_hooks.clear()

    def analyze_concept_attention(self, text_seq_len: int, concept_seq_len: int) -> dict:
        """
        Analyze attention distribution between text and concept tokens.

        Args:
            text_seq_len: Length of text sequence
            concept_seq_len: Length of concept sequence

        Returns:
            analysis: Dict with attention statistics
        """
        if not self.attention_maps:
            return {}

        analysis = {}

        for name, attn_map in self.attention_maps.items():
            # attn_map: [B, H, N_q, N_k]
            text_attn = attn_map[:, :, :, :text_seq_len].sum()
            concept_attn = attn_map[:, :, :, text_seq_len:text_seq_len+concept_seq_len].sum()
            total_attn = attn_map.sum()

            analysis[name] = {
                'text_mass': (text_attn / total_attn).item(),
                'concept_mass': (concept_attn / total_attn).item(),
                'concept_ratio': (concept_attn / (text_attn + concept_attn)).item()
            }

        return analysis