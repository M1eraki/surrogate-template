from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_det_crps_train_config_exposes_ddp_local_ensemble_size() -> None:
    text = (
        REPO_ROOT / "configs" / "train_module" / "same_arch_det_crps.yaml"
    ).read_text()

    assert "ddp_local_ens: 1" in text


def test_submit_det_crps_train_forwards_ddp_local_ensemble_size() -> None:
    text = (REPO_ROOT / "scripts" / "submit_det_crps_train.sh").read_text()

    assert 'DDP_LOCAL_ENS="${DDP_LOCAL_ENS:-1}"' in text
    assert 'train_module.ddp_local_ens="${DDP_LOCAL_ENS}"' in text
