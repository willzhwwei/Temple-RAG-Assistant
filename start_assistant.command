#!/bin/bash
set -euo pipefail

# Always run from this script's project directory.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Prefer the project's virtual environment when available.
if [[ -x "$PROJECT_DIR/.venv/bin/python3" ]]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python3"
elif [[ -x "$PROJECT_DIR/venv/bin/python3" ]]; then
    PYTHON="$PROJECT_DIR/venv/bin/python3"
else
    PYTHON="$(command -v python3)"
fi

# Keep the window open so errors remain visible.
finish() {
    status=$?
    trap - EXIT

    echo ""

    if [[ "$status" -ne 0 ]]; then
        echo "Startup failed. Review the error above."
    else
        echo "Session finished."
    fi

    if [[ -t 0 ]]; then read -r -p "Press Enter to close..." || true; fi
    exit "$status"
}

trap finish EXIT

echo "Starting Temple RAG Assistant (Streamlit)..."
if ! "$PYTHON" -c "import streamlit"; then
    echo "Install dependencies with: $PYTHON -m pip install -r requirements.txt"
    exit 1
fi
HF_HUB_OFFLINE=1 "$PYTHON" -m streamlit run "$PROJECT_DIR/app.py" --server.address localhost "$@"
