"""Unified Shared Encoder (USE) for spoofing-aware speaker verification."""

from .audio import load_audio
from .frontend import W2VBertFrontend
from .fusion import sasv_score
from .model import ASVBranch, CMBranch, UnifiedSASV

__all__ = ["UnifiedSASV", "ASVBranch", "CMBranch", "W2VBertFrontend", "load_audio", "sasv_score"]
__version__ = "1.0.0"
