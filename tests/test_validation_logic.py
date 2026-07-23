"""Regression tests for repository validation logic."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts import validate_repository
from scripts import validate_results


class ResultDerivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        errors: list[str] = []
        with contextlib.redirect_stdout(io.StringIO()):
            cls.frames = validate_results.read_csvs(errors)
        if errors:
            raise AssertionError(f"Could not load authoritative fixtures: {errors}")

    def test_corruption_summaries_are_checked_against_source_tables(self) -> None:
        validate = getattr(validate_results, "validate_corruption_derivations", None)
        self.assertIsNotNone(
            validate,
            "validate_results must compare clean and severe summaries with source CSVs",
        )

        frames = {key: frame.copy(deep=True) for key, frame in self.frames.items()}
        errors: list[str] = []
        with contextlib.redirect_stdout(io.StringIO()):
            validate(frames, errors)
        self.assertEqual(errors, [])

        frames["severe"].loc[
            frames["severe"]["Corruption"] == "Low resolution",
            "Baseline accuracy",
        ] += 0.01
        errors = []
        with contextlib.redirect_stdout(io.StringIO()):
            validate(frames, errors)
        self.assertTrue(
            any("Low resolution baseline accuracy matches source table" in error for error in errors),
            errors,
        )

    def test_gradcam_summaries_are_checked_against_stability_records(self) -> None:
        validate = getattr(validate_results, "validate_gradcam_derivations", None)
        self.assertIsNotNone(
            validate,
            "validate_results must recompute Grad-CAM summaries from stability records",
        )

        stability = self.frames["gradcam_stability"].copy(deep=True)
        condition = self.frames["gradcam_condition"].copy(deep=True)
        overall = self.frames["gradcam_overall"].copy(deep=True)
        errors: list[str] = []
        with contextlib.redirect_stdout(io.StringIO()):
            validate(stability, condition, overall, errors)
        self.assertEqual(errors, [])

        overall.loc[
            overall["Model"] == "Baseline model",
            "Mean degraded Grad-CAM similarity",
        ] += 0.01
        errors = []
        with contextlib.redirect_stdout(io.StringIO()):
            validate(stability, condition, overall, errors)
        self.assertTrue(
            any("Baseline model overall Grad-CAM similarity matches records" in error for error in errors),
            errors,
        )


class ManifestValidationTests(unittest.TestCase):
    def test_manifest_hash_mismatch_is_reported(self) -> None:
        validate = getattr(validate_repository, "validate_artifact_manifest", None)
        self.assertIsNotNone(
            validate,
            "validate_repository must verify manifest sizes and hashes",
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            artifact = root / "artifact.txt"
            artifact.write_text("abc", encoding="utf-8")
            manifest = root / "ARTIFACT_MANIFEST.md"
            manifest.write_text(
                "\n".join(
                    [
                        "# Artifact Manifest",
                        "",
                        "| Final path | Type | Purpose | Size (bytes) | SHA256 |",
                        "|---|---|---|---:|---|",
                        "| `artifact.txt` | Report | Test artefact. | 3 | `incorrect` |",
                    ]
                ),
                encoding="utf-8",
            )

            errors: list[str] = []
            with contextlib.redirect_stdout(io.StringIO()):
                validate(errors, root=root, manifest_path=manifest)
            self.assertTrue(
                any("SHA256 mismatch for manifest artefact: artifact.txt" in error for error in errors),
                errors,
            )


if __name__ == "__main__":
    unittest.main()
