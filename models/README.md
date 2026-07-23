# Model Checkpoints

Git LFS was not installed in the inspected environment:

```text
git: 'lfs' is not a git command.
```

The model checkpoints were therefore moved to `models/local/` and ignored by Git. Do not commit `.pth` checkpoint files through normal Git.

PyTorch checkpoint serialization is pickle-backed. Only load checkpoints from a trusted source, and verify the SHA256 hash before loading. The preserved notebook's baseline reload cell uses `torch.load(..., weights_only=False)`, which must not be used with an untrusted replacement file.

## Local Checkpoints

| Model | Filename | Size | SHA256 |
|---|---|---:|---|
| Baseline ResNet18 | `baseline_resnet18_best.pth` | 44,791,819 bytes | `0066ffae411df8489dad9d8c6fa3a397aa800e1fafdb6cdd63aafceaa2a8ed12` |
| Augmented ResNet18 | `augmented_resnet18_best.pth` | 44,791,883 bytes | `12a7b63159c0b31bb4c5416d66e933929651670a4b3c88cd6dc33ae8a667045e` |

## Expected Local Placement

If checkpoints are distributed separately, place them at:

```text
models/local/baseline_resnet18_best.pth
models/local/augmented_resnet18_best.pth
```

Create the ignored local directory when needed:

```bash
mkdir -p models/local
```

Download URL placeholder:

```text
https://drive.google.com/drive/folders/1VuSMPjOVrZ8NuAKu8NwoblCz4i5xw_04?usp=sharing
```

After placing the files locally, verify their hashes:

```bash
sha256sum models/local/baseline_resnet18_best.pth
sha256sum models/local/augmented_resnet18_best.pth
```

The baseline checkpoint corresponds to the baseline ResNet18 model trained with base preprocessing. The augmented checkpoint corresponds to the ResNet18 model trained with the image-quality augmentation pipeline.
