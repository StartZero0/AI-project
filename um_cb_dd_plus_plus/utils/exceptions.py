"""
Exception hierarchy for UM-CB-DD++ framework
"""

class UMCBDDError(Exception):
    """Base exception for UM-CB-DD++ framework"""
    pass

class DatasetError(UMCBDDError):
    """Dataset loading and preprocessing errors"""
    pass

class WhiteningError(UMCBDDError):
    """Whitening transformation errors"""
    pass

class ConvergenceError(UMCBDDError):
    """Optimization convergence failures"""
    pass

class GenerationError(UMCBDDError):
    """Generative model errors"""
    pass

class QualityControlError(UMCBDDError):
    """Quality control and verification errors"""
    pass