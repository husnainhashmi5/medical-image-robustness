# Legacy and Intermediate Results

This directory preserves earlier or intermediate CSV outputs unchanged. They are retained for transparency and provenance, not as the primary source for final reporting.

The notebook shows that the saved baseline checkpoint was reloaded and re-evaluated before final reporting. The corrected baseline files in `results/baseline/` and the final comparison files in `results/final/` supersede these legacy files.

## File Classification

| Legacy file | Classification | Superseding file | Conflict or reason retained |
|---|---|---|---|
| `baseline_test_metrics.csv` | Intermediate clean baseline summary | `../final/final_clean_model_comparison.csv` | Same baseline clean metrics, but it is a standalone early summary and does not include the final augmented comparison. |
| `resolution_experiment_results.csv` | Superseded baseline-resolution filename | `../baseline/corrected_baseline_resolution_results.csv` | Byte-identical to the corrected baseline resolution file, but the corrected filename documents the final checkpoint-derived reporting stage. |
| `noise_experiment_results.csv` | Superseded baseline-noise filename | `../baseline/corrected_baseline_noise_results.csv` | Byte-identical to the corrected baseline noise file, but the corrected filename documents the final checkpoint-derived reporting stage. |
| `blur_experiment_results.csv` | Superseded baseline-blur filename | `../baseline/corrected_baseline_blur_results.csv` | Byte-identical to the corrected baseline blur file, but the corrected filename documents the final checkpoint-derived reporting stage. |
| `contrast_experiment_results.csv` | Superseded baseline-contrast filename | `../baseline/corrected_baseline_contrast_results.csv` | Byte-identical to the corrected baseline contrast file, but the corrected filename documents the final checkpoint-derived reporting stage. |
| `severe_corruption_comparison.csv` | Intermediate baseline-only severe summary | `../final/final_severe_model_comparison.csv` | It reports only baseline severe-condition results and lacks augmented comparisons and improvement columns. |
| `verified_clean_model_comparison.csv` | Intermediate clean comparison | `../final/final_clean_model_comparison.csv` | It matches the final clean comparison numerically except for a last-digit floating representation in the baseline F1 value. |

## Reporting Guidance

Use the corrected and final files outside this directory for any final numerical claim. Use these legacy files only when describing project provenance or earlier analysis stages.
