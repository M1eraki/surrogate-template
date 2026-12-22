# MyModel

Weather surrogate models built on the
[Flow framework](https://github.com/flow-esm/flow-framework).

## Folder Structure

```
MyModel-flow-framework/
├── configs/                    # Hydra configuration files
├── data/                       # Data directory
├── flow-core/                  # Pinned Flow core submodule
├── flow-train/                 # Pinned Flow training submodule
├── flow-forecast/              # Pinned Flow forecast submodule
├── scripts/                    # Project and cluster launchers
├── MyModel/                    # Project adapters and model code
│   ├── modules/                # Flow-backed project modules
│   ├── networks/               # Project network architectures
│   ├── pipelines/              # Compatibility and custom processors
│   └── interpret/              # SAE and interpretability code
└── tests/                      # Project-specific tests
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Conda or pip

### Setup

1. **Clone the repository**:
```bash
git clone --recurse-submodules <your-repo-url>
cd MyModel-flow-framework
```

2. **Create conda environment**:
```bash
conda env create -f environment.yml
conda activate MyModel
```

3. **Install dependencies**:

Initialize submodules when using an existing clone, then install the Flow
packages and this project in editable mode:

```bash
git submodule update --init --recursive
pip install -r requirements.txt
pip install -e .
```

To update framework pins deliberately, use `git submodule update --remote`
and commit the resulting gitlink changes after validation.

4. **Verify installation**:

Run the project suite together with all pinned Flow submodule suites:

```bash
flow-test
```

Training and forecast entry points are:

```bash
flow-train experiments=same_arch_det_train
mymodel-forecast experiments=same_arch_det_forecast
```

`mymodel-forecast-trusted` is retained for locally generated legacy
checkpoints that require `torch.load(weights_only=False)`. The normal
`mymodel-forecast` command keeps Flow's safer checkpoint loading behavior.

Historical imports under `MyModel.data`, `MyModel.pipelines`,
`MyModel.modules.train_module`, `MyModel.modules.forecast_module`, and selected
`MyModel.forecast` modules are compatibility exports. New generic framework
code should import from `flow_core`, `flow_train`, or `flow_forecast` directly.

The repository-local `evaluation` tree is intentionally not part of the
framework migration. It may be an external symlink and remains the source for
the 27 local evaluation tests. Those tests require the local evaluation code
and scientific data products; the migration must not delete that directory.

## Citation

If you use this template, please cite:

```bibtex
@software{Ji2026XuanJi,
  author = {Ji, Chaopeng},
  title  = {CoolSurrogateProject},
  year   = {2026},
  url    = {https://github.com/M1eraki/surrogate-template}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Contact

## Contact

Chaopeng Ji - [chaopeng.ji@enpc.fr]

## Acknowledgments

Built with:
- [Flow framework](https://github.com/flow-esm/flow-framework)
- [Xarray](https://docs.xarray.dev/)
- [PyTorch](https://pytorch.org/)
- [PyTorch Lightning](https://lightning.ai/)
- [Hydra](https://hydra.cc/)
- [Weights & Biases](https://wandb.ai/)

---
This project was originally created from the legacy
[surrogate-template](https://github.com/flow-esm/surrogate-template) and has
been migrated to the Flow framework while preserving project-specific model,
SAE, interpretability, and evaluation workflows.
