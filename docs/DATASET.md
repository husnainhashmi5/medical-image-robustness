# Dataset

## Name

PneumoniaMNIST, accessed through MedMNIST.

## Task

Binary image classification:

| Label | Class |
|---|---|
| 0 | normal |
| 1 | pneumonia |

## Split Sizes

| Split | Images |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |

## Class Imbalance

The notebook reports these class counts:

| Split | Normal | Pneumonia |
|---|---:|---:|
| Training | 1,214 | 3,494 |
| Validation | 135 | 389 |
| Test | 234 | 390 |

The training split contains substantially more pneumonia images than normal images. The project used class-weighted cross-entropy to address this imbalance during training.

## Access

The notebook downloads the dataset through MedMNIST with `download=True`. Dataset images are not included in this repository and should not be redistributed here.

## Intended Research Use

This repository uses PneumoniaMNIST as a benchmark for studying robustness and explainability behavior under synthetic image degradation. It is suitable for computational research review and reproducibility exercises.

## Dataset Limitations

PneumoniaMNIST is a benchmark dataset with low-resolution images compared with typical clinical chest radiographs. Benchmark performance should not be interpreted as patient-level clinical evidence.

No patient-level claims, clinical-diagnostic claims, or deployment claims are supported by this dataset analysis.
