.PHONY: help install notebook validate manifest

help:
	@echo "Available targets:"
	@echo "  install   Install notebook/runtime dependencies"
	@echo "  notebook  Launch Jupyter Notebook"
	@echo "  validate  Run validation tests and repository checks"
	@echo "  manifest  Print SHA256 hashes for preserved artefacts"

install:
	python -m pip install -r requirements.txt

notebook:
	jupyter notebook notebooks/medical_image_robustness.ipynb

validate:
	python -m unittest discover -s tests -v
	python scripts/validate_results.py
	python scripts/validate_repository.py

manifest:
	find notebooks results figures reports models -type f -exec sha256sum {} \;
