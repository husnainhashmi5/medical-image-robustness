"""Validate repository structure and lightweight artefact integrity.

This script does not train models, load checkpoints, download datasets, or
alter repository data.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from urllib.parse import unquote

import nbformat
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    ".gitignore",
    ".gitattributes",
    "requirements.txt",
    "requirements-ci.txt",
    "Makefile",
    ".github/workflows/validate-repository.yml",
    "notebooks/medical_image_robustness.ipynb",
    "models/README.md",
    "results/README.md",
    "results/legacy/README.md",
    "reports/README.md",
    "reports/final_research_summary.md",
    "reports/legacy/README.md",
    "reports/legacy/final_research_summary_original.md",
    "docs/METHODOLOGY.md",
    "docs/REPRODUCIBILITY.md",
    "docs/DATASET.md",
    "docs/MODEL_CARD.md",
    "docs/LIMITATIONS.md",
    "docs/TRANSPARENCY.md",
    "docs/ARTIFACT_MANIFEST.md",
    "scripts/validate_results.py",
    "scripts/validate_repository.py",
    "figures/severe_accuracy_comparison.png",
    "figures/severe_specificity_comparison.png",
    "figures/selected_gradcam_examples.png",
    "figures/gradcam_normal_comparison.png",
    "figures/gradcam_pneumonia_comparison.png",
]


AUTHORITATIVE_CSVS = [
    "results/baseline/corrected_baseline_resolution_results.csv",
    "results/baseline/corrected_baseline_noise_results.csv",
    "results/baseline/corrected_baseline_blur_results.csv",
    "results/baseline/corrected_baseline_contrast_results.csv",
    "results/augmented/augmented_resolution_results.csv",
    "results/augmented/augmented_noise_results.csv",
    "results/augmented/augmented_blur_results.csv",
    "results/augmented/augmented_contrast_results.csv",
    "results/final/final_clean_model_comparison.csv",
    "results/final/final_severe_model_comparison.csv",
    "results/final/final_improvement_percentage_points.csv",
    "results/final/final_research_findings.csv",
    "results/final/hypothesis_results.csv",
    "results/explainability/gradcam_stability_results.csv",
    "results/explainability/gradcam_condition_summary.csv",
    "results/explainability/gradcam_overall_summary.csv",
]


MARKDOWN_LINK_PATTERN = re.compile(r"(!?)\[[^\]]*\]\(([^)]+)\)")
MANIFEST_ROW_PATTERN = re.compile(
    r"^\|\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|$"
)


def record(condition: bool, message: str, errors: list[str]) -> None:
    prefix = "PASS" if condition else "FAIL"
    print(f"{prefix}: {message}")
    if not condition:
        errors.append(message)


def is_external_or_placeholder(target: str) -> bool:
    stripped = target.strip()
    lowered = stripped.lower()
    return (
        not stripped
        or stripped.startswith("#")
        or stripped.startswith("mailto:")
        or "://" in stripped
        or stripped.startswith("REPLACE_WITH_")
    )


def clean_markdown_target(target: str) -> str:
    target = target.strip().strip("'\"")
    if " " in target and not target.startswith("<"):
        target = target.split()[0]
    target = target.strip("<>")
    target = target.split("#", 1)[0]
    return unquote(target)


def validate_required_files(errors: list[str]) -> None:
    for rel_path in REQUIRED_FILES:
        path = ROOT / rel_path
        record(path.exists(), f"Required file exists: {rel_path}", errors)


def validate_notebook(errors: list[str]) -> None:
    notebook_path = ROOT / "notebooks/medical_image_robustness.ipynb"
    try:
        with notebook_path.open("r", encoding="utf-8") as handle:
            nbformat.read(handle, as_version=4)
        record(True, "Notebook JSON is valid nbformat", errors)
    except Exception as exc:  # pragma: no cover - CLI diagnostics.
        record(False, f"Notebook JSON validation failed: {exc}", errors)


def validate_csvs(errors: list[str]) -> None:
    for rel_path in AUTHORITATIVE_CSVS:
        path = ROOT / rel_path
        try:
            frame = pd.read_csv(path)
            record(not frame.empty, f"CSV is readable and non-empty: {rel_path}", errors)
        except Exception as exc:  # pragma: no cover - CLI diagnostics.
            record(False, f"CSV read failed for {rel_path}: {exc}", errors)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact_manifest(
    errors: list[str],
    root: Path = ROOT,
    manifest_path: Path | None = None,
) -> None:
    """Verify manifest entries against preserved artefacts without requiring local checkpoints."""
    manifest = manifest_path or root / "docs/ARTIFACT_MANIFEST.md"
    if not manifest.exists():
        record(False, f"Artifact manifest is missing: {manifest}", errors)
        return

    entries: dict[str, tuple[int, str]] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = MANIFEST_ROW_PATTERN.match(line)
        if not match:
            continue
        rel_path, _artifact_type, _purpose, size_text, expected_hash = match.groups()
        record(rel_path not in entries, f"Manifest path is unique: {rel_path}", errors)
        entries[rel_path] = (int(size_text), expected_hash.lower())

    record(bool(entries), "Artifact manifest contains parseable entries", errors)

    for rel_path, (expected_size, expected_hash) in entries.items():
        path = (root / rel_path).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError:
            record(False, f"Manifest path leaves repository: {rel_path}", errors)
            continue

        if not path.exists():
            if rel_path.startswith("models/local/"):
                record(
                    True,
                    f"Manifest checkpoint is documented but absent from this checkout: {rel_path}",
                    errors,
                )
                continue
            record(False, f"Manifest artefact is missing: {rel_path}", errors)
            continue

        record(
            path.stat().st_size == expected_size,
            f"Size matches manifest for artefact: {rel_path}",
            errors,
        )
        actual_hash = file_sha256(path)
        record(
            actual_hash == expected_hash,
            f"SHA256 matches manifest for artefact: {rel_path}"
            if actual_hash == expected_hash
            else f"SHA256 mismatch for manifest artefact: {rel_path}",
            errors,
        )

    research_candidates = {
        path.relative_to(root).as_posix()
        for directory, pattern in (
            ("notebooks", "*"),
            ("results", "*.csv"),
            ("figures", "*"),
            ("reports", "*.md"),
            ("models/local", "*.pth"),
            ("models/local", "*.pt"),
        )
        for path in (root / directory).rglob(pattern)
        if path.is_file() and path.name != "README.md"
    }
    for rel_path in sorted(research_candidates - set(entries)):
        record(False, f"Research artefact is not listed in manifest: {rel_path}", errors)


def validate_readme_images(errors: list[str]) -> None:
    readme = ROOT / "README.md"
    if not readme.exists():
        record(False, "README.md exists for image-reference validation", errors)
        return
    text = readme.read_text(encoding="utf-8")
    image_targets = [
        clean_markdown_target(target)
        for marker, target in MARKDOWN_LINK_PATTERN.findall(text)
        if marker == "!" and not is_external_or_placeholder(target)
    ]
    record(bool(image_targets), "README contains local image references", errors)
    for target in image_targets:
        path = (readme.parent / target).resolve()
        record(path.exists(), f"README image exists: {target}", errors)


def validate_markdown_paths(errors: list[str]) -> None:
    for markdown_path in ROOT.rglob("*.md"):
        if ".git" in markdown_path.parts:
            continue
        text = markdown_path.read_text(encoding="utf-8")
        for marker, target in MARKDOWN_LINK_PATTERN.findall(text):
            if is_external_or_placeholder(target):
                continue
            cleaned = clean_markdown_target(target)
            if not cleaned:
                continue
            resolved = (markdown_path.parent / cleaned).resolve()
            try:
                resolved.relative_to(ROOT)
            except ValueError:
                record(False, f"{markdown_path.relative_to(ROOT)} links outside repository: {target}", errors)
                continue
            record(resolved.exists(), f"Markdown link exists: {markdown_path.relative_to(ROOT)} -> {cleaned}", errors)


def validate_checkpoint_handling(errors: list[str]) -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    gitattributes = (ROOT / ".gitattributes").read_text(encoding="utf-8") if (ROOT / ".gitattributes").exists() else ""
    checkpoint_paths = sorted(ROOT.rglob("*.pth")) + sorted(ROOT.rglob("*.pt"))
    lfs_configured = "*.pth filter=lfs" in gitattributes or "*.pt filter=lfs" in gitattributes

    if checkpoint_paths:
        local_patterns_present = (
            "models/local/*.pth" in gitignore
            or "*.pth" in gitignore
            or "models/local/*.pt" in gitignore
            or "*.pt" in gitignore
        )
        record(local_patterns_present, "Local checkpoint ignore pattern is present", errors)

    for path in checkpoint_paths:
        rel = path.relative_to(ROOT)
        under_local = rel.parts[:2] == ("models", "local")
        if under_local:
            record(True, f"Checkpoint is stored locally outside normal Git tracking: {rel}", errors)
        elif lfs_configured:
            record(True, f"Checkpoint outside models/local is covered by Git LFS policy: {rel}", errors)
        else:
            record(False, f"Checkpoint is not under models/local and Git LFS is not configured: {rel}", errors)

    if not checkpoint_paths:
        record((ROOT / "models/README.md").exists(), "No local checkpoints present; models/README.md documents placement", errors)


def main() -> int:
    errors: list[str] = []
    validate_required_files(errors)
    validate_notebook(errors)
    validate_csvs(errors)
    validate_artifact_manifest(errors)
    validate_readme_images(errors)
    validate_markdown_paths(errors)
    validate_checkpoint_handling(errors)

    print()
    if errors:
        print(f"FAIL: repository validation completed with {len(errors)} error(s).")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASS: repository structure and lightweight artefact checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
