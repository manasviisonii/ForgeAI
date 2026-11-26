#!/usr/bin/env bash
# One command for an unseen brief + document folder:
#   scripts/run_hidden.sh "<one-paragraph brief>" /path/to/docs [--no-llm]
set -euo pipefail
cd "$(dirname "$0")/.."
BRIEF="${1:?brief}"; DOCS="${2:?docs folder}"; shift 2 || true
python -m forgeai hidden --brief "$BRIEF" --docs "$DOCS" "$@"
