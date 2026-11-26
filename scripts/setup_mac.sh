#!/usr/bin/env bash
# macOS setup: venv + deps (+ optional Ollama model). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv && source .venv/bin/activate
pip install -q -U pip && pip install -q -e ".[ui,dev]"
echo "Optional (full open-model mode):  brew install ollama && ollama serve & ollama pull qwen2.5:3b"
echo "Optional dense retrieval:         pip install sentence-transformers"
python -m forgeai doctor
