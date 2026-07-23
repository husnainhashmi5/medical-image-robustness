# Evaluating the Robustness and Explainability of Deep-Learning Models for Pneumonia Classification Under Image Degradation

**Author:** HAFIZ MUHAMMAD HUSNAIN SHAH

**Research status:** Independent computational research project. Not peer reviewed. Not clinically validated. Not suitable for clinical diagnosis.

**Repository URL:** `https://github.com/husnainhashmi5/medical-image-robustness`

## Abstract

This project evaluates how image degradation affects ResNet18-based binary pneumonia classification on PneumoniaMNIST. A baseline transfer-learning model and an image-quality-augmented transfer-learning model were compared on clean images and on synthetically degraded test images. The final artefacts show that clean-image accuracy alone hid an important failure mode: the baseline model retained very high sensitivity under severe degradation while specificity collapsed, producing a strong false-positive bias toward pneumonia. Within this experiment, augmentation was descriptively associated with substantially higher severe-condition specificity and accuracy. Grad-CAM comparisons were also performed, but only on two selected images, so those findings are exploratory rather than conclusive evidence of clinical reasoning.

## Research Motivation

Medical-image classifiers are often evaluated on clean benchmark data, but real imaging workflows can include lower resolution, noise, blur, and contrast variation. This project investigates whether clean performance remains informative under image degradation, and whether image-quality augmentation can reduce degradation-related failure modes.

The work is a technical proof-of-concept. It is not clinical evidence.

## Research Questions

1. How does image degradation affect ResNet18 pneumonia classification performance on PneumoniaMNIST?
2. Does image-quality augmentation improve performance under severe degradation within this experiment?
3. Do Grad-CAM activation maps appear more stable for the augmented model under degraded inputs?

## Hypotheses

| Hypothesis | Statement | Status |
|---|---|---|
| H1 | Accuracy and specificity decline as the severity of the four tested degradations increases. | Descriptively supported within this experiment. |
| H2 | The augmented run has higher accuracy and specificity than the baseline under severe degradation. | Descriptively supported within this experiment. |
| H3 | The augmented model has more stable Grad-CAM maps under degraded inputs. | Exploratory evidence only. |

No statistical hypothesis tests or uncertainty intervals were performed, so these are descriptive findings rather than statistically established conclusions.

## Dataset Summary

The project uses PneumoniaMNIST through MedMNIST. PneumoniaMNIST is a binary image-classification benchmark with grayscale chest X-ray images labelled as:

| Label | Class |
|---|---|
| 0 | normal |
| 1 | pneumonia |

The notebook downloaded the predefined MedMNIST splits:

| Split | Images |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |

The training split is imbalanced, with 1,214 normal images and 3,494 pneumonia images. The test split contains 234 normal images and 390 pneumonia images.

Dataset images are not redistributed in this repository. The notebook downloads them through MedMNIST.

## Model Architecture and Training

Both models used ResNet18 initialized with ImageNet weights. The final fully connected layer was replaced with a two-class output layer for normal and pneumonia prediction. The notebook reports 11,177,538 total parameters and 11,177,538 trainable parameters, so the full model was fine-tuned.

The input pipeline resized PneumoniaMNIST images to 128 x 128, converted grayscale images to three channels, converted them to tensors, and applied ImageNet normalization.

Both models used weighted cross-entropy to account for class imbalance. The optimizer was AdamW with learning rate 0.0001 and weight decay 0.0001. Both configurations used validation-loss-based model selection with early-stopping patience 2. The baseline completed five recorded epochs; early stopping was not triggered, and the retained state was from epoch 4 with validation loss 0.0314. The augmented run stopped after epoch 3 and retained the epoch-1 state with validation loss 0.0580. ReduceLROnPlateau patience was 2 for the baseline and 1 for the augmented run.

## Baseline and Augmented Training

The baseline model used the base preprocessing pipeline only.

The augmented model used the same architecture, class-weighted loss, AdamW settings, batch size, and early-stopping patience, but used a different scheduler patience and additional image-quality and mild geometric augmentations:

| Augmentation | Notebook setting |
|---|---|
| Random affine | degrees=5, translate=(0.02, 0.02), scale=(0.97, 1.03), fill=0 |
| Random low resolution | sizes=(96, 64), final size=128, probability=0.35 |
| Random Gaussian blur | kernel size=5, sigma=(0.5, 1.5), probability=0.25 |
| Color jitter | brightness=0.10, contrast=0.25 |
| Random Gaussian noise | std sampled from 0.01 to 0.06, probability=0.35 |

## Corruption Definitions

The test-set corruption experiments used synthetic degradation levels:

| Corruption | Clean | Mild | Moderate | Severe |
|---|---:|---:|---:|---:|
| Low resolution | 128 x 128 | 96 x 96 | 64 x 64 | 32 x 32 |
| Gaussian noise std | 0.00 | 0.03 | 0.06 | 0.10 |
| Gaussian blur kernel/sigma | 1 / 0.0 | 5 / 1.0 | 9 / 2.0 | 15 / 4.0 |
| Contrast factor | 1.00 | 0.75 | 0.50 | 0.25 |

All degraded images were returned to the 128 x 128 model input size and normalized with the same ImageNet normalization values.

## Evaluation Metrics

The project reports accuracy, precision, sensitivity, specificity, F1 score, AUROC, and confusion matrices. Sensitivity is recall for the pneumonia class. Specificity measures correct classification of normal images.

AUROC and metrics computed from a fixed decision rule answer different questions. AUROC summarizes ranking quality over thresholds, while accuracy, sensitivity, specificity, precision, and F1 describe decisions produced by the model's argmax rule. In this project, AUROC could remain relatively high while argmax-based specificity collapsed under severe degradation.

## Clean-Performance Comparison

Authoritative source: [`results/final/final_clean_model_comparison.csv`](results/final/final_clean_model_comparison.csv)

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 score | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline ResNet18 | 0.910256 | 0.876126 | 0.997436 | 0.764957 | 0.932854 | 0.983552 |
| Augmented ResNet18 | 0.915064 | 0.890951 | 0.984615 | 0.799145 | 0.935445 | 0.977986 |

The clean results are close. However, the degradation experiments show that clean accuracy alone did not reveal the main failure mode.

## Severe-Corruption Comparison

Authoritative source: [`results/final/final_severe_model_comparison.csv`](results/final/final_severe_model_comparison.csv)

| Corruption | Baseline accuracy | Augmented accuracy | Baseline specificity | Augmented specificity | Accuracy improvement | Specificity improvement |
|---|---:|---:|---:|---:|---:|---:|
| Low resolution | 0.661859 | 0.833333 | 0.098291 | 0.572650 | 17.15 points | 47.44 points |
| Gaussian noise | 0.625000 | 0.767628 | 0.000000 | 0.380342 | 14.26 points | 38.03 points |
| Gaussian blur | 0.625000 | 0.687500 | 0.000000 | 0.166667 | 6.25 points | 16.67 points |
| Reduced contrast | 0.644231 | 0.738782 | 0.051282 | 0.307692 | 9.46 points | 25.64 points |

Average severe-condition improvement:

| Metric | Mean improvement |
|---|---:|
| Accuracy | 11.78 percentage points |
| Specificity | 31.94 percentage points |

## Main Findings

The baseline model's sensitivity stayed near 100% under severe degradation, but specificity collapsed. Under severe Gaussian noise and severe Gaussian blur, baseline specificity was 0%, meaning every normal test image was classified as pneumonia under the argmax decision rule. This is a strong false-positive bias toward pneumonia.

The augmented model improved severe-condition specificity in all four degradation settings. The largest specificity improvement occurred under low resolution, followed by Gaussian noise, reduced contrast, and Gaussian blur. These findings are descriptive and supported within this experiment; they do not prove general clinical robustness.

![Accuracy under severe image degradation](figures/severe_accuracy_comparison.png)

**Figure 1.** Severe-degradation accuracy comparison. The augmented model had higher accuracy than the baseline model under all four severe corruption settings.

![Specificity under severe image degradation](figures/severe_specificity_comparison.png)

**Figure 2.** Severe-degradation specificity comparison. The baseline model showed very low specificity under severe degradation, especially for Gaussian noise and Gaussian blur.

## Grad-CAM Explainability

Grad-CAM was computed using `layer4[-1].conv2` as the target layer. Each map targeted the image's true class, not necessarily the model's predicted class. Consequently, when a degraded normal image was misclassified as pneumonia, its displayed heatmap represented the normal-class score and did not explain the erroneous pneumonia prediction. Cosine similarity between each degraded true-class Grad-CAM map and the corresponding clean map was used as a spatial-stability measure.

The selected examples were test index 119 (normal) and test index 425 (pneumonia). For each class, the notebook first restricted candidates to images correctly classified by both models on clean input, then chose the candidate with the highest minimum true-class confidence across the two models. This high-confidence, non-random selection further limits generalization. The overall means below average eight degraded records per model: two selected images under four severe degradation conditions.

Authoritative sources:

- [`results/explainability/gradcam_stability_results.csv`](results/explainability/gradcam_stability_results.csv)
- [`results/explainability/gradcam_condition_summary.csv`](results/explainability/gradcam_condition_summary.csv)
- [`results/explainability/gradcam_overall_summary.csv`](results/explainability/gradcam_overall_summary.csv)

| Model | Mean degraded Grad-CAM similarity | Correct predictions in selected degraded examples |
|---|---:|---:|
| Baseline model | 0.697548 | 62.5% |
| Augmented model | 0.814885 | 100.0% |

![Selected Grad-CAM source examples](figures/selected_gradcam_examples.png)

**Figure 3.** The two selected examples used for Grad-CAM comparison.

![Grad-CAM normal comparison](figures/gradcam_normal_comparison.png)

**Figure 4.** Grad-CAM comparison for the selected normal image. The top row is the baseline model and the bottom row is the augmented model. In this selected example, the baseline model misclassified the normal image as pneumonia under low resolution, Gaussian noise, and Gaussian blur, while the augmented model classified it as normal under the same displayed degraded conditions. All heatmaps target the true normal class.

![Grad-CAM pneumonia comparison](figures/gradcam_pneumonia_comparison.png)

**Figure 5.** Grad-CAM comparison for the selected pneumonia image. The top row is the baseline model and the bottom row is the augmented model. Both models classified the selected pneumonia example as pneumonia under the displayed conditions, but the true-class heatmap locations and shapes changed under degradation.

Grad-CAM similarity does not establish clinical correctness. The maps are low-resolution explanations of model activation patterns, not radiologist annotations. Because only two selected images were used, the explainability result must be treated as exploratory.

## Important Limitations

- One benchmark dataset was used.
- PneumoniaMNIST is low resolution relative to real clinical radiographs.
- The corruptions were synthetic.
- Only one architecture, ResNet18, was evaluated.
- The project includes one baseline training run and one augmented training run.
- No uncertainty intervals, statistical hypothesis tests, or multiple-seed analysis were performed.
- The notebook places augmentation design after inspection of baseline test-set degradation results, so the augmented comparison may be test-informed rather than a prospective held-out estimate.
- No external validation dataset was used.
- No radiologist review was performed.
- Classification used the fixed argmax decision rule.
- Calibration was not assessed.
- Grad-CAM was evaluated on two non-random, high-confidence selected examples.
- Grad-CAM targeted the true class; for a misclassification, the map does not explain the predicted class.
- Grad-CAM similarity does not prove clinical reasoning or clinically correct localization.
- The project is not suitable for clinical diagnosis.

## Ethical and Clinical-Use Warning

This repository is for research and educational review only. The models and results are not clinically validated, not peer reviewed, and not suitable for clinical diagnosis, triage, treatment decisions, or patient-facing use.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── CONTRIBUTING.md
├── requirements.txt
├── requirements-ci.txt
├── Makefile
├── notebooks/
│   └── medical_image_robustness.ipynb
├── models/
│   ├── README.md
│   └── local/
│       ├── baseline_resnet18_best.pth
│       └── augmented_resnet18_best.pth
├── results/
│   ├── baseline/
│   ├── augmented/
│   ├── explainability/
│   ├── final/
│   └── legacy/
├── figures/
├── reports/
├── docs/
├── scripts/
├── tests/
│   └── test_validation_logic.py
└── .github/
    └── workflows/
        └── validate-repository.yml
```

The `models/local/` checkpoint files are intentionally ignored by Git because Git LFS is not installed in the inspected environment.

## Installation

Python 3.12 is recommended because the recorded notebook environment used Python 3.12.13. On a POSIX shell, create and activate an isolated environment, then install the notebook dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For lightweight repository validation only:

```bash
python -m pip install -r requirements-ci.txt
```

The notebook output records Python 3.12.13, PyTorch 2.11.0+cu128, MedMNIST 3.0.2, and a Tesla T4 GPU in Google Colab. The two directly recorded package releases are constrained in `requirements.txt`; exact versions for the remaining packages and the original torchvision build were not recorded.

## Reproduction Instructions

To inspect or rerun the workflow:

```bash
jupyter notebook notebooks/medical_image_robustness.ipynb
```

The notebook is a stateful, Colab-oriented computational record rather than a one-command local pipeline. Before running it locally:

1. Skip the in-notebook MedMNIST installation cell if the requirements are already installed.
2. Replace `/content/...` save paths with a separate local output directory.
3. Skip the Google Drive mount and backup cells, or replace `project_folder` with that local output directory.
4. Use `num_workers=0` if the recorded multiprocessing DataLoader cleanup warnings recur.
5. Do not write rerun outputs over the authoritative CSVs in this repository.

The notebook downloads PneumoniaMNIST through MedMNIST. Rerunning the training cells will retrain models and may produce different checkpoints or metrics unless the environment and stochastic behavior are controlled. The repository does not claim bit-for-bit deterministic reproduction.

To validate the packaged results without retraining:

```bash
python scripts/validate_results.py
python scripts/validate_repository.py
```

or:

```bash
make validate
```

## Data Access

The dataset is accessed through MedMNIST in the notebook. Dataset images are not redistributed here. Users must comply with the MedMNIST dataset terms and should treat this benchmark as research data, not as a source of patient-level clinical conclusions.

## Model Checkpoints

Local checkpoint files inspected in this workspace:

| Model | Local filename | Location |
|---|---|---|
| Baseline ResNet18 | `baseline_resnet18_best.pth` | `models/local/` |
| Augmented ResNet18 | `augmented_resnet18_best.pth` | `models/local/` |

Because Git LFS was not available, these files are ignored by Git. If sharing the repository publicly, place downloadable checkpoint files at `https://drive.google.com/drive/folders/1VuSMPjOVrZ8NuAKu8NwoblCz4i5xw_04?usp=sharing` and document the download process in [`models/README.md`](models/README.md). Do not commit the `.pth` files through normal Git.

PyTorch checkpoints use a pickle-backed format. Only load files from a trusted source after verifying the documented SHA256 hash; the preserved notebook's reload cell uses `weights_only=False` and must not be run on an untrusted replacement file.

## Code and Artefact Availability

The notebook, result CSVs, figures, reports, documentation, and validation scripts are organized in this repository. Final reported values should be cited from the authoritative CSVs under `results/final/`, `results/baseline/`, `results/augmented/`, and `results/explainability/`.

The reviewed narrative is [`reports/final_research_summary.md`](reports/final_research_summary.md). The exact notebook-generated predecessor is retained under `reports/legacy/` for provenance and should not be cited as the current report.

Detailed supporting documents are available in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/DATASET.md`](docs/DATASET.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), [`docs/TRANSPARENCY.md`](docs/TRANSPARENCY.md), and [`docs/ARTIFACT_MANIFEST.md`](docs/ARTIFACT_MANIFEST.md).

## Final Academic Report

The finalized professor-facing academic report is available in PDF format:

- [Final Academic Research Report](reports/Hafiz_Muhammad_Husnain_Shah_Final_Academic_Research_Report.pdf)

The report presents the verified checkpoint-derived results, corruption-specific robustness analysis, exploratory Grad-CAM analysis, methodological limitations, reproducibility information, author contribution, and AI-assistance disclosure.

The PDF is the recommended version for supervisor, scholarship, and academic review. Numerical claims should also be checked against the authoritative CSV files under `results/`.

## Author Contribution

The author executed the experimental workflow in Google Colab, trained and evaluated both models, inspected the outputs, reloaded the saved baseline checkpoint to verify final results, analysed corruption-specific errors, and prepared the project artefacts.

## AI-Assistance Disclosure

Generative AI tools were used for coding guidance, language editing, research-package organization, and documentation support. The author executed the experiments, reviewed outputs, verified the numerical results against saved artefacts, and approved the final interpretations.

## Citation

Please cite this repository using [`CITATION.cff`](CITATION.cff). No DOI, ORCID, or institutional affiliation is currently recorded in this package.

## License

Original repository code and documentation are released under the MIT License. See [`LICENSE`](LICENSE).

## Contact

Author contact: `husnain4work@gmail.com`
