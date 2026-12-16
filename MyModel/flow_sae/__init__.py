"""Shared paths for flow SAE analyses. Training inputs stay in data/sae."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "data" / "flow_sae"
os.environ.setdefault("MPLCONFIGDIR", str(RESULTS_DIR / ".mplconfig"))


def dictionary_output_dir(sae_path: Path, root: Path = RESULTS_DIR) -> Path:
    """Keep atlas and spectrum caches separate by layer and dictionary."""
    dictionary = Path(sae_path).parent
    return root / dictionary.parent.name / dictionary.name


def group_output_dir(sae_path: Path) -> Path:
    """Shared directory for the flow grouping and month/hour map scripts."""
    dictionary = Path(sae_path).parent
    return RESULTS_DIR / (
        f"sae_dominant_feature_groups_{dictionary.parent.name}_{dictionary.name}"
    )
