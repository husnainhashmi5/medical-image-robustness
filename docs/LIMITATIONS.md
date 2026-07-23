# Limitations

This project should be interpreted as a technical proof-of-concept, not clinical evidence.

- One benchmark dataset was used.
- PneumoniaMNIST has low native resolution compared with typical clinical chest radiographs.
- The image degradations were synthetic.
- Only one architecture, ResNet18, was evaluated.
- The project records one baseline training run and one augmented training run.
- No uncertainty intervals were computed.
- No statistical hypothesis tests were performed.
- No multiple-seed analysis was performed.
- The notebook places augmentation design after inspection of baseline test-set degradation results. The augmented comparison may therefore be test-informed and is not an unbiased prospective held-out estimate.
- No external validation dataset was used.
- No radiologist review was performed.
- Classification used a fixed argmax decision rule.
- Calibration was not assessed, so confidence values should not be interpreted as calibrated clinical probabilities.
- Grad-CAM has limited spatial resolution and can be sensitive to implementation choices.
- Only two Grad-CAM examples were used.
- The selected Grad-CAM examples were not random: within each class, the notebook chose the jointly clean-correct image with the highest minimum true-class confidence across the two models.
- Grad-CAM targeted the true class. When a degraded image was misclassified, its map did not explain the predicted class.
- Grad-CAM cosine similarity measures map stability, not clinical correctness, anatomical validity, or agreement with radiologist annotation.
- The conclusions are descriptive rather than causal.
- The work is not peer reviewed.
- The work is not clinically validated.
- The models are not suitable for clinical diagnosis.
