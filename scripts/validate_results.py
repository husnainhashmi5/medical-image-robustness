"""Validate authoritative numerical result artefacts.

This script reads CSV files only. It does not train models, load checkpoints,
download datasets, or alter any repository data.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9


AUTHORITATIVE_FILES = {
    "baseline_resolution": ROOT / "results/baseline/corrected_baseline_resolution_results.csv",
    "baseline_noise": ROOT / "results/baseline/corrected_baseline_noise_results.csv",
    "baseline_blur": ROOT / "results/baseline/corrected_baseline_blur_results.csv",
    "baseline_contrast": ROOT / "results/baseline/corrected_baseline_contrast_results.csv",
    "augmented_resolution": ROOT / "results/augmented/augmented_resolution_results.csv",
    "augmented_noise": ROOT / "results/augmented/augmented_noise_results.csv",
    "augmented_blur": ROOT / "results/augmented/augmented_blur_results.csv",
    "augmented_contrast": ROOT / "results/augmented/augmented_contrast_results.csv",
    "clean": ROOT / "results/final/final_clean_model_comparison.csv",
    "severe": ROOT / "results/final/final_severe_model_comparison.csv",
    "improvements": ROOT / "results/final/final_improvement_percentage_points.csv",
    "findings": ROOT / "results/final/final_research_findings.csv",
    "hypotheses": ROOT / "results/final/hypothesis_results.csv",
    "gradcam_stability": ROOT / "results/explainability/gradcam_stability_results.csv",
    "gradcam_condition": ROOT / "results/explainability/gradcam_condition_summary.csv",
    "gradcam_overall": ROOT / "results/explainability/gradcam_overall_summary.csv",
}


EXPECTED_COLUMNS = {
    "baseline_resolution": ["Reduced size", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "baseline_noise": ["Condition", "Noise std", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "baseline_blur": ["Condition", "Kernel size", "Sigma", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "baseline_contrast": ["Condition", "Contrast factor", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "augmented_resolution": ["Reduced size", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "augmented_noise": ["Condition", "Noise std", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "augmented_blur": ["Condition", "Kernel size", "Sigma", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "augmented_contrast": ["Condition", "Contrast factor", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "clean": ["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"],
    "severe": ["Corruption", "Baseline accuracy", "Augmented accuracy", "Baseline specificity", "Augmented specificity", "Accuracy improvement", "Specificity improvement"],
    "improvements": ["Corruption", "Accuracy improvement (points)", "Specificity improvement (points)"],
    "findings": ["Finding", "Baseline", "Augmented", "Change"],
    "hypotheses": ["Hypothesis", "Decision", "Evidence"],
    "gradcam_stability": ["Model", "Example class", "Condition", "True class", "Prediction", "Correct", "Confidence", "Grad-CAM cosine similarity"],
    "gradcam_condition": ["Model", "Condition", "Mean Grad-CAM similarity", "Correct predictions (%)", "Mean confidence"],
    "gradcam_overall": ["Model", "Mean degraded Grad-CAM similarity", "Correct predictions (%)"],
}


EXPECTED_ROWS = {
    "baseline_resolution": 4,
    "baseline_noise": 4,
    "baseline_blur": 4,
    "baseline_contrast": 4,
    "augmented_resolution": 4,
    "augmented_noise": 4,
    "augmented_blur": 4,
    "augmented_contrast": 4,
    "clean": 2,
    "severe": 4,
    "improvements": 4,
    "findings": 5,
    "hypotheses": 3,
    "gradcam_stability": 20,
    "gradcam_condition": 8,
    "gradcam_overall": 2,
}


EXPECTED_CLEAN = {
    "Baseline ResNet18": {
        "Accuracy": 0.9102564102564102,
        "Precision": 0.8761261261261262,
        "Sensitivity": 0.9974358974358974,
        "Specificity": 0.7649572649572649,
        "F1 score": 0.9328537170263789,
        "AUROC": 0.9835524873986412,
    },
    "Augmented ResNet18": {
        "Accuracy": 0.9150641025641025,
        "Precision": 0.8909512761020881,
        "Sensitivity": 0.9846153846153847,
        "Specificity": 0.7991452991452992,
        "F1 score": 0.9354445797807551,
        "AUROC": 0.9779859741398204,
    },
}


EXPECTED_SEVERE_POINTS = {
    "Low resolution": (17.147435897435905, 47.43589743589743),
    "Gaussian noise": (14.262820512820518, 38.034188034188034),
    "Gaussian blur": (6.25, 16.666666666666664),
    "Reduced contrast": (9.455128205128204, 25.641025641025646),
}


CORRUPTION_SOURCES = {
    "Low resolution": {
        "baseline": "baseline_resolution",
        "augmented": "augmented_resolution",
        "selector_column": "Reduced size",
        "clean_value": 128,
        "severe_value": 32,
    },
    "Gaussian noise": {
        "baseline": "baseline_noise",
        "augmented": "augmented_noise",
        "selector_column": "Condition",
        "clean_value": "Clean",
        "severe_value": "Severe",
    },
    "Gaussian blur": {
        "baseline": "baseline_blur",
        "augmented": "augmented_blur",
        "selector_column": "Condition",
        "clean_value": "Clean",
        "severe_value": "Severe",
    },
    "Reduced contrast": {
        "baseline": "baseline_contrast",
        "augmented": "augmented_contrast",
        "selector_column": "Condition",
        "clean_value": "Clean",
        "severe_value": "Severe",
    },
}


def close(actual: float, expected: float, tolerance: float = TOLERANCE) -> bool:
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def record(condition: bool, message: str, errors: list[str]) -> None:
    prefix = "PASS" if condition else "FAIL"
    print(f"{prefix}: {message}")
    if not condition:
        errors.append(message)


def read_csvs(errors: list[str]) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for key, path in AUTHORITATIVE_FILES.items():
        if not path.exists():
            record(False, f"Missing {path.relative_to(ROOT)}", errors)
            continue
        try:
            frames[key] = pd.read_csv(path)
            record(True, f"Readable {path.relative_to(ROOT)}", errors)
        except Exception as exc:  # pragma: no cover - message is for CLI diagnostics.
            record(False, f"Could not read {path.relative_to(ROOT)}: {exc}", errors)
    return frames


def validate_shapes(frames: dict[str, pd.DataFrame], errors: list[str]) -> None:
    for key, expected_columns in EXPECTED_COLUMNS.items():
        frame = frames.get(key)
        if frame is None:
            continue
        record(list(frame.columns) == expected_columns, f"{key} columns match expected schema", errors)
        record(len(frame) == EXPECTED_ROWS[key], f"{key} has {EXPECTED_ROWS[key]} data rows", errors)


def validate_clean_metrics(clean: pd.DataFrame, errors: list[str]) -> None:
    for model_name, expected_metrics in EXPECTED_CLEAN.items():
        row = clean.loc[clean["Model"] == model_name]
        record(len(row) == 1, f"Clean comparison contains one row for {model_name}", errors)
        if len(row) != 1:
            continue
        row = row.iloc[0]
        for metric, expected_value in expected_metrics.items():
            actual_value = float(row[metric])
            record(close(actual_value, expected_value), f"{model_name} {metric} equals {expected_value}", errors)


def validate_corruption_derivations(
    frames: dict[str, pd.DataFrame],
    errors: list[str],
) -> None:
    """Cross-check final clean and severe tables against corruption source CSVs."""
    required = {"clean", "severe"} | {
        source_name
        for source in CORRUPTION_SOURCES.values()
        for source_name in (source["baseline"], source["augmented"])
    }
    if not required.issubset(frames):
        return

    clean = frames["clean"]
    severe = frames["severe"]
    clean_metrics = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1 score", "AUROC"]

    for corruption, source in CORRUPTION_SOURCES.items():
        final_severe_row = severe.loc[severe["Corruption"] == corruption]
        record(len(final_severe_row) == 1, f"Final severe table contains one {corruption} row", errors)
        if len(final_severe_row) != 1:
            continue
        final_severe_row = final_severe_row.iloc[0]

        for model_key, model_name, prefix in (
            ("baseline", "Baseline ResNet18", "Baseline"),
            ("augmented", "Augmented ResNet18", "Augmented"),
        ):
            source_name = str(source[model_key])
            source_frame = frames[source_name]
            selector_column = str(source["selector_column"])
            clean_source_row = source_frame.loc[
                source_frame[selector_column] == source["clean_value"]
            ]
            severe_source_row = source_frame.loc[
                source_frame[selector_column] == source["severe_value"]
            ]
            final_clean_row = clean.loc[clean["Model"] == model_name]

            record(
                len(clean_source_row) == 1,
                f"{source_name} contains one clean source row",
                errors,
            )
            record(
                len(severe_source_row) == 1,
                f"{source_name} contains one severe source row",
                errors,
            )
            if len(clean_source_row) != 1 or len(severe_source_row) != 1 or len(final_clean_row) != 1:
                continue

            clean_source_row = clean_source_row.iloc[0]
            severe_source_row = severe_source_row.iloc[0]
            final_clean_row = final_clean_row.iloc[0]

            for metric in clean_metrics:
                record(
                    close(float(final_clean_row[metric]), float(clean_source_row[metric])),
                    f"{source_name} clean {metric} matches final clean comparison",
                    errors,
                )

            for metric in ("accuracy", "specificity"):
                final_column = f"{prefix} {metric}"
                source_column = metric.title()
                record(
                    close(
                        float(final_severe_row[final_column]),
                        float(severe_source_row[source_column]),
                    ),
                    f"{corruption} {model_key} {metric} matches source table",
                    errors,
                )


def validate_severe_improvements(
    severe: pd.DataFrame,
    improvements: pd.DataFrame,
    findings: pd.DataFrame,
    errors: list[str],
) -> None:
    for corruption, (expected_accuracy_points, expected_specificity_points) in EXPECTED_SEVERE_POINTS.items():
        row = severe.loc[severe["Corruption"] == corruption]
        point_row = improvements.loc[improvements["Corruption"] == corruption]
        record(len(row) == 1, f"Severe comparison contains {corruption}", errors)
        record(len(point_row) == 1, f"Improvement table contains {corruption}", errors)
        if len(row) != 1 or len(point_row) != 1:
            continue
        row = row.iloc[0]
        point_row = point_row.iloc[0]
        accuracy_improvement = float(row["Augmented accuracy"]) - float(row["Baseline accuracy"])
        specificity_improvement = float(row["Augmented specificity"]) - float(row["Baseline specificity"])
        record(close(float(row["Accuracy improvement"]), accuracy_improvement), f"{corruption} accuracy improvement is internally consistent", errors)
        record(close(float(row["Specificity improvement"]), specificity_improvement), f"{corruption} specificity improvement is internally consistent", errors)
        record(close(float(point_row["Accuracy improvement (points)"]), expected_accuracy_points), f"{corruption} accuracy points equal expected value", errors)
        record(close(float(point_row["Specificity improvement (points)"]), expected_specificity_points), f"{corruption} specificity points equal expected value", errors)

    mean_accuracy = severe["Accuracy improvement"].astype(float).mean() * 100.0
    mean_specificity = severe["Specificity improvement"].astype(float).mean() * 100.0
    record(close(mean_accuracy, 11.778846153846157), "Mean severe accuracy improvement is 11.778846153846157 points", errors)
    record(close(mean_specificity, 31.944444444444443), "Mean severe specificity improvement is 31.944444444444443 points", errors)

    mean_acc_row = findings.loc[findings["Finding"] == "Mean severe-condition accuracy"]
    mean_spec_row = findings.loc[findings["Finding"] == "Mean severe-condition specificity"]
    if len(mean_acc_row) == 1:
        record(close(float(mean_acc_row.iloc[0]["Change"]) * 100.0, mean_accuracy), "Final findings mean accuracy change matches severe table", errors)
    else:
        record(False, "Final findings contains mean severe-condition accuracy row", errors)
    if len(mean_spec_row) == 1:
        record(close(float(mean_spec_row.iloc[0]["Change"]) * 100.0, mean_specificity), "Final findings mean specificity change matches severe table", errors)
    else:
        record(False, "Final findings contains mean severe-condition specificity row", errors)


def validate_gradcam(gradcam_overall: pd.DataFrame, findings: pd.DataFrame, errors: list[str]) -> None:
    expected = {
        "Baseline model": 0.6975481323897839,
        "Augmented model": 0.8148852959275246,
    }
    for model_name, expected_value in expected.items():
        row = gradcam_overall.loc[gradcam_overall["Model"] == model_name]
        record(len(row) == 1, f"Grad-CAM summary contains {model_name}", errors)
        if len(row) == 1:
            actual_value = float(row.iloc[0]["Mean degraded Grad-CAM similarity"])
            record(close(actual_value, expected_value), f"{model_name} mean degraded Grad-CAM similarity equals {expected_value}", errors)

    finding_row = findings.loc[findings["Finding"] == "Mean degraded Grad-CAM similarity"]
    record(len(finding_row) == 1, "Final findings contains mean degraded Grad-CAM similarity row", errors)
    if len(finding_row) == 1:
        row = finding_row.iloc[0]
        record(close(float(row["Baseline"]), expected["Baseline model"]), "Final findings baseline Grad-CAM value matches summary", errors)
        record(close(float(row["Augmented"]), expected["Augmented model"]), "Final findings augmented Grad-CAM value matches summary", errors)


def validate_gradcam_derivations(
    stability: pd.DataFrame,
    condition_summary: pd.DataFrame,
    overall_summary: pd.DataFrame,
    errors: list[str],
) -> None:
    """Recompute Grad-CAM summaries from the per-example stability records."""
    degraded = stability.loc[stability["Condition"] != "Clean"].copy()
    degraded["Correct numeric"] = degraded["Correct"].astype(float)

    for (model_name, condition), group in degraded.groupby(["Model", "Condition"]):
        row = condition_summary.loc[
            (condition_summary["Model"] == model_name)
            & (condition_summary["Condition"] == condition)
        ]
        record(
            len(row) == 1,
            f"{model_name} {condition} condition summary contains one row",
            errors,
        )
        if len(row) != 1:
            continue
        row = row.iloc[0]
        record(
            close(
                float(row["Mean Grad-CAM similarity"]),
                float(group["Grad-CAM cosine similarity"].mean()),
            ),
            f"{model_name} {condition} Grad-CAM similarity matches records",
            errors,
        )
        record(
            close(
                float(row["Correct predictions (%)"]),
                float(group["Correct numeric"].mean() * 100.0),
            ),
            f"{model_name} {condition} correctness matches records",
            errors,
        )
        record(
            close(float(row["Mean confidence"]), float(group["Confidence"].mean())),
            f"{model_name} {condition} confidence matches records",
            errors,
        )

    for model_name, group in degraded.groupby("Model"):
        row = overall_summary.loc[overall_summary["Model"] == model_name]
        record(
            len(row) == 1,
            f"{model_name} overall Grad-CAM summary contains one row",
            errors,
        )
        if len(row) != 1:
            continue
        row = row.iloc[0]
        record(
            close(
                float(row["Mean degraded Grad-CAM similarity"]),
                float(group["Grad-CAM cosine similarity"].mean()),
            ),
            f"{model_name} overall Grad-CAM similarity matches records",
            errors,
        )
        record(
            close(
                float(row["Correct predictions (%)"]),
                float(group["Correct numeric"].mean() * 100.0),
            ),
            f"{model_name} overall correctness matches records",
            errors,
        )


def main() -> int:
    errors: list[str] = []
    frames = read_csvs(errors)
    validate_shapes(frames, errors)

    if "clean" in frames:
        validate_clean_metrics(frames["clean"], errors)
    validate_corruption_derivations(frames, errors)
    if {"severe", "improvements", "findings"}.issubset(frames):
        validate_severe_improvements(frames["severe"], frames["improvements"], frames["findings"], errors)
    if {"gradcam_overall", "findings"}.issubset(frames):
        validate_gradcam(frames["gradcam_overall"], frames["findings"], errors)
    if {"gradcam_stability", "gradcam_condition", "gradcam_overall"}.issubset(frames):
        validate_gradcam_derivations(
            frames["gradcam_stability"],
            frames["gradcam_condition"],
            frames["gradcam_overall"],
            errors,
        )

    print()
    if errors:
        print(f"FAIL: validation completed with {len(errors)} error(s).")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASS: all authoritative numerical result checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
