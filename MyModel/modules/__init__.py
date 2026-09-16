"""Project-owned training and inference modules built on Flow bases."""

from .data_module import MyModelTrainDataModule
from .forecast_module import ForecastModule, InferenceModule
from .geoarches_det_forecast_module import GeoArchesDetForecastModule
from .geoarches_det_train_module import GeoArchesDetTrainModule
from .same_arch_det_crps_forecast_module import (
    SameArchDetCRPSForecastModule,
)
from .same_arch_det_crps_train_module import SameArchDetCRPSTrainModule
from .same_arch_flow_crps_train_module import SameArchFlowCRPSTrainModule
from .same_arch_flow_forecast_module import SameArchFlowForecastModule
from .same_arch_flow_train_module import SameArchFlowTrainModule
from .same_arch_forecast_module import SameArchForecastModule
from .same_arch_train_module import SameArchTrainModule
from .single_state_residual import (
    SingleStateResidualForecastModule,
    SingleStateResidualTrainingModule,
)
from .train_module import TrainingModule


__all__ = [
    "ForecastModule",
    "GeoArchesDetForecastModule",
    "GeoArchesDetTrainModule",
    "InferenceModule",
    "MyModelTrainDataModule",
    "SameArchDetCRPSForecastModule",
    "SameArchDetCRPSTrainModule",
    "SameArchFlowCRPSTrainModule",
    "SameArchFlowForecastModule",
    "SameArchFlowTrainModule",
    "SameArchForecastModule",
    "SameArchTrainModule",
    "SingleStateResidualForecastModule",
    "SingleStateResidualTrainingModule",
    "TrainingModule",
]
