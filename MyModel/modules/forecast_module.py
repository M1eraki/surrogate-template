"""Compatibility alias for the inference base now owned by flow-core."""

from flow_core.inference import InferenceModule

ForecastModule = InferenceModule

__all__ = ["ForecastModule", "InferenceModule"]
