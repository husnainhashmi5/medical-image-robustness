# Model Card

This model card covers the two ResNet18 models preserved in this repository.

## Models

| Model | Checkpoint filename | Description |
|---|---|---|
| Baseline ResNet18 | `baseline_resnet18_best.pth` | ResNet18 fine-tuned with base preprocessing only. |
| Augmented ResNet18 | `augmented_resnet18_best.pth` | ResNet18 fine-tuned with image-quality and mild geometric augmentation. |

Because Git LFS was not available, local checkpoints are stored under `models/local/` and ignored by Git.

## Architecture

Both models use ResNet18 initialized with ImageNet weights. The final fully connected layer was replaced with a two-class output layer. The notebook reports 11,177,538 trainable parameters.

## Intended Use

The models are intended for computational research on robustness and explainability under synthetic image degradation.

## Out-of-Scope Use

The models must not be used for:

- clinical diagnosis;
- medical triage;
- treatment decisions;
- patient-facing decision support;
- claims of clinical reliability or deployment readiness.

## Input Format

The notebook uses PneumoniaMNIST images resized to 128 x 128, converted from grayscale to three channels, converted to tensors, and normalized with ImageNet mean and standard deviation.

## Output Classes

| Output index | Class |
|---|---|
| 0 | normal |
| 1 | pneumonia |

## Training Data

The training data are the PneumoniaMNIST training split:

| Class | Training images |
|---|---:|
| normal | 1,214 |
| pneumonia | 3,494 |

## Evaluation Data

The primary evaluation data are the PneumoniaMNIST test split:

| Class | Test images |
|---|---:|
| normal | 234 |
| pneumonia | 390 |

Synthetic degradation experiments were applied to the test split.

## Clean Metrics

Authoritative source: `results/final/final_clean_model_comparison.csv`

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 score | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline ResNet18 | 0.910256 | 0.876126 | 0.997436 | 0.764957 | 0.932854 | 0.983552 |
| Augmented ResNet18 | 0.915064 | 0.890951 | 0.984615 | 0.799145 | 0.935445 | 0.977986 |

## Degraded-Condition Behaviour

Under severe degradation, the baseline model showed a strong false-positive failure mode. Sensitivity remained at or near 1.0, while specificity fell sharply. Under severe Gaussian noise and severe Gaussian blur, baseline specificity was 0.0.

The augmented model had higher severe-condition accuracy and specificity in all four final severe comparisons:

| Corruption | Accuracy improvement | Specificity improvement |
|---|---:|---:|
| Low resolution | 17.15 percentage points | 47.44 percentage points |
| Gaussian noise | 14.26 percentage points | 38.03 percentage points |
| Gaussian blur | 6.25 percentage points | 16.67 percentage points |
| Reduced contrast | 9.46 percentage points | 25.64 percentage points |

These are descriptive results from one experimental run, not statistically established effects.

The notebook's Grad-CAM analysis used one high-confidence selected example per class. Maps targeted the true class, so a map from a misclassified input does not explain the predicted class. The reported cosine similarities are exploratory stability measurements, not evidence of clinical correctness.

## Ethical Warning

The models are not clinically validated and are not suitable for clinical diagnosis. Errors under degradation, class imbalance, possible calibration issues, and the lack of external validation make clinical use inappropriate.

## Limitations

- Single benchmark dataset.
- Low native image resolution.
- Synthetic corruption definitions.
- One architecture.
- One baseline training run and one augmented training run.
- No uncertainty intervals or statistical tests.
- No external validation.
- No radiologist review.
- Fixed argmax decision rule.
- Grad-CAM analysis limited to two non-random selected examples and true-class target maps.
- Augmentation design may be informed by the earlier baseline test-degradation analysis shown in the notebook.
