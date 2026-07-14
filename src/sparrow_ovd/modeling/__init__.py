"""Experimental modeling components for SPARROW-OVD ablations.

These modules are self-contained prototypes. They are not wired into the
Ultralytics/YOLOE training path.
"""

from .prompt_head import DynamicPromptHead, FixedTopKPredictions, LowRankPromptAdapter

__all__ = ["DynamicPromptHead", "FixedTopKPredictions", "LowRankPromptAdapter"]
