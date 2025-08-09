"""
UM-CB-DD++: Unsupervised Multimodal Concept-Bottleneck Dataset Distillation

A complete implementation of the research framework for creating compact,
interpretable, and auditable multimodal datasets through unsupervised
concept discovery and prototype-based distillation.
"""

__version__ = "1.0.0"
__author__ = "Research Implementation Team"

from .utils.config import UMCBDDConfig
from .utils.exceptions import *
from .utils.logging_utils import setup_logging

__all__ = [
    'UMCBDDConfig',
    'UMCBDDError',
    'DatasetError',
    'WhiteningError',
    'ConvergenceError',
    'GenerationError',
    'QualityControlError',
    'setup_logging'
]