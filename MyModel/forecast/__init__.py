"""Compatibility namespace for forecast APIs now owned by Flow."""

from .checkpoint import load_forecast_model
from .forecast_model import ForecastModel
from .training_config import resolve_forecast_config

__all__ = ["ForecastModel", "load_forecast_model", "resolve_forecast_config"]
