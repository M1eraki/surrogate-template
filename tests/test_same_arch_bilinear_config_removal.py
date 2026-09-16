from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_same_arch_det_bilinear_training_configs_are_removed():
    removed_paths = [
        "configs/experiments/same_arch_det_train_bilinear.yaml",
        "configs/experiments/same_arch_det_forecast_bilinear.yaml",
        "configs/network/same_arch_det_transformer_bilinear.yaml",
    ]

    for relative_path in removed_paths:
        assert not (ROOT / relative_path).exists()


def test_flow_bilinear_configs_and_shared_implementation_remain():
    retained_paths = [
        "configs/experiments/same_arch_flow_train_bilinear.yaml",
        "configs/experiments/same_arch_flow_forecast_bilinear.yaml",
        "configs/network/same_arch_flow_transformer_bilinear.yaml",
        "MyModel/networks/same_arch_transformer_bilinear.py",
        "MyModel/networks/transformer_conv_bilinear.py",
    ]

    for relative_path in retained_paths:
        assert (ROOT / relative_path).exists()
