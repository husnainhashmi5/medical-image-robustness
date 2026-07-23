# Evaluating the Robustness and Explainability of Deep-Learning Models for Pneumonia Classification Under Image Degradation

**Research status:** Independent computational research project. Not peer reviewed. Not clinically validated. Not suitable for clinical diagnosis.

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

The augmented run had slightly higher clean accuracy, specificity
and F1 score, while sensitivity and AUROC were slightly lower.

## Robustness findings

For both models, accuracy and specificity decreased as severity
increased across the four tested degradations. Under severe noise
and severe blur, baseline specificity fell to 0%, showing that
every normal test image was classified as pneumonia under the fixed
argmax decision rule.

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

The examples were selected non-randomly. For each class, the
notebook chose the jointly clean-correct test image with the
highest minimum true-class confidence across the two models.
Grad-CAM maps targeted the true class, not necessarily the
predicted class.

The baseline model's average degraded-image Grad-CAM similarity
was 0.698. The augmented model's average
similarity was 0.815.

For these selected true-class maps, the augmented model had higher
average Grad-CAM cosine similarity than the baseline model.

This explainability analysis is exploratory because it used only
two selected test images. It should not be treated as a complete
clinical explanation study. For a misclassified image, the
true-class map does not explain the model's predicted class, and
map similarity does not establish clinical correctness.

## Hypothesis decisions

H1 was descriptively supported within this experiment: accuracy
and specificity declined as the severity of the four tested
degradations increased.

H2 was descriptively supported within this experiment:
image-quality augmentation was associated with higher accuracy
and specificity under all four severe degradation conditions.

H3 produced exploratory evidence only. The selected true-class
maps changed under degradation and the augmented model had a
higher mean cosine similarity, but a larger and independently
reviewed explainability analysis is needed.

## Limitations

1. PneumoniaMNIST is a single low-resolution benchmark dataset.
2. Only ResNet18 was evaluated.
3. The degradations were synthetically generated.
4. No external hospital dataset was used.
5. The model was not assessed by radiologists.
6. One baseline run and one augmented run were evaluated; no
   uncertainty intervals, statistical tests or multiple-seed
   analysis were performed.
7. The notebook places augmentation design after the baseline
   test-degradation analysis, so the comparison may be
   test-informed.
8. Classification used a fixed argmax decision rule, and
   probability calibration was not assessed.
9. Grad-CAM has limited spatial resolution and does not prove
   clinical reasoning.
10. Only two non-random images were included in the Grad-CAM
    comparison, and maps targeted the true class.
11. These models are research prototypes and are not suitable for
   clinical diagnosis.

## Future work

Future research should evaluate additional architectures,
external datasets, model calibration and uncertainty estimation.
The Grad-CAM analysis should be expanded to more images and
reviewed against clinically meaningful lung regions. Robustness
should also be tested using real acquisition artefacts and images
from different medical institutions.

## Conclusion

The baseline ResNet18 achieved 91.03% clean-image accuracy, but its
specificity fell sharply under severe degradation. Severe
degradation was accompanied by a strong observed bias toward
predicting pneumonia,
including 0% specificity under severe noise and severe blur.

Within this single-run experiment, image-quality augmentation was
associated with higher severe-condition accuracy and specificity
across all four degradation types. The improvement was largest
for low-resolution and noisy images. These descriptive findings
indicate that clean-test accuracy alone did not reveal the
baseline model's false-positive failure mode.

## Transparency

Generative AI tools were used for coding guidance, language
editing, research-package organization and documentation support.
The author executed the experiments, reviewed outputs, verified
the numerical results against saved artefacts and approved the
final interpretations.
