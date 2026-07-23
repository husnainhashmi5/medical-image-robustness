# Evaluating the Robustness and Explainability of Deep-Learning Models
# for Pneumonia Classification Under Image Degradation

## Objective

This study evaluated how reduced resolution, Gaussian noise,
Gaussian blur and reduced contrast affect a ResNet18 pneumonia
classification model. It also tested whether image-quality
augmentation improves robustness.

## Clean-image performance

The baseline model achieved 91.03% accuracy, 99.74% sensitivity,
76.50% specificity, an F1 score of 93.29% and an AUROC of 98.36%.

The augmented model achieved 91.51% accuracy, 98.46% sensitivity,
79.91% specificity, an F1 score of 93.54% and an AUROC of 97.80%.

Augmentation therefore slightly improved clean accuracy,
specificity and F1 score, while sensitivity and AUROC decreased
slightly.

## Robustness findings

All four image degradations reduced the performance of the
baseline model. Under severe noise and severe blur, baseline
specificity fell to 0%, showing that every normal image was
classified as pneumonia.

Compared with the baseline model, the augmented model improved
severe-condition accuracy by:

- 17.15 percentage points for low resolution
- 14.26 percentage points for Gaussian noise
- 6.25 percentage points for Gaussian blur
- 9.46 percentage points for reduced contrast

The average accuracy improvement was 11.78 percentage points.

The augmented model improved severe-condition specificity by:

- 47.44 percentage points for low resolution
- 38.03 percentage points for Gaussian noise
- 16.67 percentage points for Gaussian blur
- 25.64 percentage points for reduced contrast

The average specificity improvement was 31.94 percentage points.

## Explainability findings

Grad-CAM was used to compare spatial activation patterns for one
normal and one pneumonia image under clean and degraded
conditions.

The baseline model's average degraded-image Grad-CAM similarity
was 0.698. The augmented model's average
similarity was 0.815.

The augmented model had higher average Grad-CAM stability than the baseline model.

This explainability analysis is exploratory because it used only
two selected test images. It should not be treated as a complete
clinical explanation study.

## Hypothesis decisions

H1 was supported. Model performance declined as image quality
worsened.

H2 was supported. Image-quality augmentation substantially
improved robustness, especially specificity under severe
degradation.

H3 produced exploratory evidence only. The Grad-CAM results
suggest that image degradation changes model attention, but a
larger explainability analysis is needed.

## Limitations

1. PneumoniaMNIST is a small and low-resolution benchmark dataset.
2. Only ResNet18 was evaluated.
3. The degradations were synthetically generated.
4. No external hospital dataset was used.
5. The model was not assessed by radiologists.
6. Grad-CAM has limited spatial resolution and does not prove
   clinical reasoning.
7. Only two images were included in the Grad-CAM comparison.
8. These models are research prototypes and are not suitable for
   clinical diagnosis.

## Future work

Future research should evaluate additional architectures,
external datasets, model calibration and uncertainty estimation.
The Grad-CAM analysis should be expanded to more images and
reviewed against clinically meaningful lung regions. Robustness
should also be tested using real acquisition artefacts and images
from different medical institutions.

## Conclusion

The baseline ResNet18 achieved strong clean-image pneumonia
classification performance but was highly vulnerable to image
degradation. Severe degradation caused a strong bias toward
predicting pneumonia, producing extremely low specificity.

Training with image-quality augmentation substantially improved
robustness across all four degradation types. The improvement was
largest for low-resolution and noisy images. These findings show
that clean-test accuracy alone is not sufficient for evaluating a
medical-image classifier. Robustness, class-specific errors and
explainability should also be considered before deployment.
