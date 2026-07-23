# Reproducibility

This repository is organized so the saved results can be inspected and validated without retraining either model.

## Recorded Environment

The notebook output records:

| Component | Recorded value |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu128 |
| MedMNIST | 3.0.2 |
| GPU availability | True |
| GPU | Tesla T4 |

The notebook metadata records a Python 3 kernel, Google Colab provenance, GPU accelerator, and T4 GPU type. Exact full package versions for all dependencies are not available.

## CPU and GPU Notes

The original workflow was executed in Google Colab with a Tesla T4 GPU. Validation scripts do not require a GPU. Rerunning training on CPU may be slow and may not reproduce the saved checkpoints exactly.

## Environment Setup

Python 3.12 is recommended. On a POSIX shell, create an isolated environment for notebook execution:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For lightweight validation only:

```bash
python -m pip install -r requirements-ci.txt
```

## Dataset Download

The notebook downloads PneumoniaMNIST through MedMNIST with:

```python
DataClass(split="train", download=True, size=128)
DataClass(split="val", download=True, size=128)
DataClass(split="test", download=True, size=128)
```

The repository does not redistribute dataset images.

## Launching the Notebook

```bash
jupyter notebook notebooks/medical_image_robustness.ipynb
```

The notebook contains executed outputs from the original workflow. It is a stateful Google Colab record, not a parameterized local pipeline. Do not rerun cells unless you intend to reproduce the computations. Rerunning training cells will retrain models and may change outputs.

For local execution, review the notebook before running cells and make these adaptations:

1. Skip the notebook's MedMNIST installation cell if `requirements.txt` has already been installed.
2. Replace hard-coded `/content/...` output paths with a new local output directory.
3. Skip the **Back up your files to Google Drive** section and other Drive copy cells, or replace `project_folder` with the local output directory.
4. Keep rerun outputs separate from the authoritative CSVs packaged under `results/`.
5. If the multiprocessing cleanup warnings preserved in the baseline training output recur, use `num_workers=0`; later notebook loaders already use this setting.

Cells must be run in order because later sections depend on models, DataLoaders, DataFrames, and path variables created earlier.

## Validation Scripts

Run:

```bash
python -m unittest discover -s tests -v
python scripts/validate_results.py
python scripts/validate_repository.py
```

or:

```bash
make validate
```

The validation scripts read CSV, Markdown, notebook JSON, and local file metadata. They do not train models, download the dataset, load checkpoints, or alter data.

## Checkpoint Locations

Git LFS was not installed in the inspected environment. The checkpoints were therefore moved to:

```text
models/local/baseline_resnet18_best.pth
models/local/augmented_resnet18_best.pth
```

`models/local/*.pth` is ignored by Git. Public distribution should use an external checkpoint download location, documented with the placeholder `https://drive.google.com/drive/folders/1VuSMPjOVrZ8NuAKu8NwoblCz4i5xw_04?usp=sharing`.

Checkpoint files must be treated as executable-risk inputs because PyTorch serialization is pickle-backed. Verify the SHA256 hashes in `models/README.md` before loading. The preserved notebook's baseline reload cell specifies `weights_only=False`, so it must never be run against an untrusted replacement checkpoint.

## Artefact Provenance

The final reported values are preserved as CSV files under:

- `results/baseline/`
- `results/augmented/`
- `results/final/`
- `results/explainability/`

The earlier or intermediate CSV files are retained under `results/legacy/`.

The notebook shows that the saved baseline checkpoint was reloaded and re-evaluated before corrected final baseline reporting. The corrected baseline files are therefore the authoritative baseline results.

## Reproducibility Limitations

- The project records one baseline training run and one augmented training run.
- No multiple-seed experiment was performed.
- No uncertainty intervals were computed.
- No bit-for-bit deterministic reproduction is claimed.
- The notebook records fixed seeds for some operations, such as Gaussian-noise evaluation and the augmented training DataLoader generator, but a complete global random-seeding protocol is not recorded.
- The augmentation design appears in the notebook after the baseline degradation experiments. This means the augmentation strategy may be informed by observed test-degradation behavior and should be interpreted as a proof-of-concept rather than a locked prospective protocol.
- The notebook requires manual path changes outside Colab and does not provide a parameterized command-line reproduction pipeline.
- Rerunning the notebook in a different hardware, CUDA, PyTorch, or MedMNIST environment may produce different checkpoints and metrics.
