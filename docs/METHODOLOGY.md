# Methodology

This document summarizes methods that are directly supported by the notebook and saved artefacts.

## Dataset

The notebook uses PneumoniaMNIST through MedMNIST with `data_flag = "pneumoniamnist"`. The recorded task is `binary-class`, with one input channel and labels:

| Label | Class |
|---|---|
| 0 | normal |
| 1 | pneumonia |

The notebook records these split sizes:

| Split | Images |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |

Class counts recorded in the notebook:

| Split | Normal | Pneumonia |
|---|---:|---:|
| Training | 1,214 | 3,494 |
| Validation | 135 | 389 |
| Test | 234 | 390 |

## Image Preprocessing

The base transform used:

1. conversion from grayscale to three channels with `transforms.Grayscale(num_output_channels=3)`;
2. tensor conversion with `transforms.ToTensor()`;
3. ImageNet normalization with mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

The notebook first downloaded `size=28` images for dataset inspection, then reloaded all training, validation, and test splits through MedMNIST with `size=128` for model development and evaluation. Model inputs were therefore 128 x 128.

## Model Architecture

Both models used ResNet18 initialized with `ResNet18_Weights.DEFAULT`. The original 1000-class fully connected layer was replaced with `nn.Linear(input_features, 2)` for binary classification.

The notebook output reports:

| Quantity | Value |
|---|---:|
| Total parameters | 11,177,538 |
| Trainable parameters | 11,177,538 |

This indicates full fine-tuning rather than freezing the feature extractor.

## Class Imbalance Handling

The training labels were counted with `np.bincount`. Class weights were computed as:

```python
class_weights = total_samples / (2 * class_counts)
```

The notebook output records:

| Class | Weight |
|---|---:|
| normal | 1.9390 |
| pneumonia | 0.6737 |

These weights were passed to `nn.CrossEntropyLoss`.

## Optimization and Training Configuration

Both models used class-weighted cross-entropy and AdamW.

| Setting | Baseline | Augmented |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| Learning rate | 0.0001 | 0.0001 |
| Weight decay | 0.0001 | 0.0001 |
| Batch size | 64 | 64 |
| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |
| Scheduler mode | min | min |
| Scheduler factor | 0.5 | 0.5 |
| Scheduler patience | 2 | 1 |
| Early-stopping patience | 2 | 2 |

The baseline notebook sequence trained one initial epoch, then allowed up to four additional epochs with validation-loss tracking. It completed all five recorded epochs; the early-stopping condition was not reached. The retained state came from epoch 4, which had the lowest recorded validation loss of 0.0314.

The augmented model allowed up to six epochs and stopped after epoch 3 because the early-stopping patience was reached. The retained state came from epoch 1, which had the lowest recorded validation loss of 0.0580.

## Baseline Training

The baseline model used the base preprocessing transform only. Training used the predefined training split with shuffling enabled. Validation loss was used to retain the best model state.

The saved baseline checkpoint was later reloaded and re-evaluated before final reporting. The corrected baseline result files under `results/baseline/` and the final comparison files under `results/final/` are the authoritative baseline outputs.

## Augmented Training

The augmented model used the same architecture and optimizer settings with the following training transform:

| Operation | Notebook setting |
|---|---|
| Grayscale to three channels | `num_output_channels=3` |
| Random affine | `degrees=5`, `translate=(0.02, 0.02)`, `scale=(0.97, 1.03)`, `fill=0` |
| Random low resolution | sizes `(96, 64)`, final size `128`, probability `0.35` |
| Random Gaussian blur | kernel size `5`, sigma range `(0.5, 1.5)`, probability `0.25` |
| Color jitter | brightness `0.10`, contrast `0.25` |
| Tensor conversion | `transforms.ToTensor()` |
| Random Gaussian noise | std sampled from `0.01` to `0.06`, probability `0.35` |
| Normalization | ImageNet mean and standard deviation |

The augmented training loader used `torch.Generator().manual_seed(42)`. The notebook also used Python's `random` module inside custom augmentation classes; a complete global random-seeding protocol was not recorded.

## Corruption Experiments

All corruption datasets used the raw test split, converted images to the required grayscale/three-channel tensor format, and applied ImageNet normalization before evaluation.

### Low Resolution

Images were resized down and then resized back to 128 x 128 using bilinear interpolation with antialiasing.

| Level | Reduced size |
|---|---:|
| Clean | 128 |
| Mild | 96 |
| Moderate | 64 |
| Severe | 32 |

### Gaussian Noise

Noise was added to one grayscale tensor channel and clamped to `[0, 1]`. The evaluation dataset used a fixed per-image seed based on `seed + index`.

| Level | Noise std |
|---|---:|
| Clean | 0.00 |
| Mild | 0.03 |
| Moderate | 0.06 |
| Severe | 0.10 |

### Gaussian Blur

Blur used `torchvision.transforms.functional.gaussian_blur`.

| Level | Kernel size | Sigma |
|---|---:|---:|
| Clean | 1 | 0.0 |
| Mild | 5 | 1.0 |
| Moderate | 9 | 2.0 |
| Severe | 15 | 4.0 |

### Reduced Contrast

Contrast was changed with `torchvision.transforms.functional.adjust_contrast`.

| Level | Contrast factor |
|---|---:|
| Clean | 1.00 |
| Mild | 0.75 |
| Moderate | 0.50 |
| Severe | 0.25 |

## Evaluation Metrics

The evaluation function collected labels, argmax predictions, and class-1 probabilities. It computed:

- accuracy;
- precision;
- sensitivity, implemented as recall for the pneumonia class;
- specificity, computed from the confusion matrix as `TN / (TN + FP)`;
- F1 score;
- AUROC from class-1 probabilities.

The confusion matrix used labels `[0, 1]`, so `tn, fp, fn, tp = cm.ravel()`.

## Confusion-Matrix Interpretation

For this task:

- true negative: normal image predicted normal;
- false positive: normal image predicted pneumonia;
- false negative: pneumonia image predicted normal;
- true positive: pneumonia image predicted pneumonia.

The key severe-degradation failure mode was a high false-positive rate in the baseline model. Sensitivity remained near 1.0 while specificity collapsed, especially under severe noise and severe blur.

## Grad-CAM Method

The notebook implemented a custom Grad-CAM class. The target layer for both models was:

```python
model.layer4[-1].conv2
```

The Grad-CAM procedure registered a forward hook, saved gradients during backpropagation for the target class score, averaged gradients spatially to obtain channel weights, combined weights with activations, applied ReLU, interpolated to 128 x 128, and normalized the map to `[0, 1]`. The target class passed to Grad-CAM was the image's true class. Predicted labels and predicted-class confidence were recorded separately.

Grad-CAM stability was measured as cosine similarity between each degraded Grad-CAM map and the corresponding clean Grad-CAM map for the same selected image and model.

Only two selected examples were used: test index 119 for the normal class and test index 425 for the pneumonia class. For each class, the notebook restricted candidates to test images correctly classified by both models on clean input, calculated the lower of the two models' true-class probabilities for each candidate, and selected the candidate with the highest such value. This was a high-confidence, non-random selection.

The overall degraded similarity averages eight records per model: two images under four severe degradation conditions. Because Grad-CAM targeted the true class, a map from a misclassified input is not an explanation of the model's predicted class. These selection and targeting details, together with the two-image sample, make the Grad-CAM findings exploratory.
