# Results Directory

This directory separates authoritative final results from older intermediate outputs.

## Authoritative Result Hierarchy

Use the following files as the primary source of truth for academic writing:

1. `results/final/final_clean_model_comparison.csv`
2. `results/final/final_severe_model_comparison.csv`
3. `results/final/final_improvement_percentage_points.csv`
4. `results/final/final_research_findings.csv`
5. `results/final/hypothesis_results.csv`
6. `results/baseline/corrected_baseline_*_results.csv`
7. `results/augmented/augmented_*_results.csv`
8. `results/explainability/gradcam_*`

## Corrected Baseline Results

The corrected baseline files are:

- `baseline/corrected_baseline_resolution_results.csv`
- `baseline/corrected_baseline_noise_results.csv`
- `baseline/corrected_baseline_blur_results.csv`
- `baseline/corrected_baseline_contrast_results.csv`

The notebook shows that the saved baseline checkpoint was reloaded and re-evaluated before final reporting. These corrected files supersede earlier baseline experiment filenames retained in `results/legacy/`.

## Augmented Results

The augmented model files are:

- `augmented/augmented_resolution_results.csv`
- `augmented/augmented_noise_results.csv`
- `augmented/augmented_blur_results.csv`
- `augmented/augmented_contrast_results.csv`

## Final Comparisons

The final comparison files are:

- `final/final_clean_model_comparison.csv`
- `final/final_severe_model_comparison.csv`
- `final/final_improvement_percentage_points.csv`
- `final/final_research_findings.csv`
- `final/hypothesis_results.csv`

These files should be cited for clean performance, severe-condition comparisons, improvement calculations, concise findings, and hypothesis decisions.

For full-precision clean metrics, `final/final_clean_model_comparison.csv` takes precedence over the six-decimal clean rows in `final/final_research_findings.csv`. The latter is a concise rounded summary, not a conflicting evaluation.

The word `Supported` in `final/hypothesis_results.csv` records the notebook's descriptive decision labels. No statistical hypothesis test, confidence interval, or multiple-seed analysis was performed; the labels must not be interpreted as statistical significance.

## Explainability Outputs

The Grad-CAM outputs are:

- `explainability/gradcam_stability_results.csv`
- `explainability/gradcam_condition_summary.csv`
- `explainability/gradcam_overall_summary.csv`

These results are exploratory because only two selected test images were examined.

## Legacy Results

Earlier or intermediate CSVs are retained in `results/legacy/` for transparency. They should not be used as the primary source for final reporting unless the purpose is to discuss provenance or intermediate analysis.
