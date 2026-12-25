"""Conditional residual flow matching on the 1.5 degree Swin U-Net grid."""

import torch

from .pole_cropped_processing import crop_pole
from .pole_cropped_train_module import _crop_lat_weights, _load_lat_values
from .same_arch_flow_train_module import SameArchFlowTrainModule


class PoleCroppedFlowTrainModule(SameArchFlowTrainModule):
    """Keep the original flow target and remove the pole before sampling noise."""

    def __init__(self, *, stats_path: str, expected_pole_lat: float, **kwargs):
        super().__init__(stats_path=stats_path, **kwargs)
        lat = _load_lat_values(stats_path, "lat_values")
        if lat.numel() != self.network.raw_grid_shape[1]:
            raise ValueError("Latitude statistics do not match the input grid.")
        self.lat_weights = _crop_lat_weights(
            self.lat_weights.flatten(), lat, self.network.pole_index, expected_pole_lat
        )

    def _build_training_tensors(self, truth: torch.Tensor):
        if tuple(truth.shape[-2:]) != self.network.raw_grid_shape:
            raise ValueError(f"Unexpected longitude/latitude shape: {truth.shape[-2:]}")
        return super()._build_training_tensors(crop_pole(truth, self.network.pole_index))

    def on_train_start(self):
        self._ema_step = self.global_step

    def on_train_batch_end(self, *args, **kwargs):
        # Match the GeoArches Swin treatment of gradient accumulation.
        if self.global_step != self._ema_step:
            super().on_train_batch_end(*args, **kwargs)
            self._ema_step = self.global_step
