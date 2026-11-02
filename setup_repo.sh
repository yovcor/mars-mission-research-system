#!/usr/bin/env bash
# Phase 0: create folder structure and virtual environment
set -e
mkdir -p data/raw data/processed src/ingestion src/retrieval src/generation src/evaluation app tests notebooks
touch src/__init__.py src/ingestion/__init__.py src/retrieval/__init__.py src/generation/__init__.py src/evaluation/__init__.py
python -m venv .venv
echo "Now activate the venv and install:"
echo "  Windows: .venv\\Scripts\\activate"
echo "  Mac/Linux: source .venv/bin/activate"
echo "  pip install -r requirements.txt"