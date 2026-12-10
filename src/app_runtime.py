"""Cheap readiness checks; never scrape, load inference models, or rebuild data."""
from pathlib import Path

import requests

from .llm_ollama import MODEL_NAME
from .judge import MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_runtime():
    # Check that the prepared data files are available.
    if not (PROJECT_ROOT / "vector_db" / "chroma.sqlite3").is_file():
        raise RuntimeError("Prepared ChromaDB data is missing. Run the documented data maintenance step.")
    if not any((PROJECT_ROOT / "scraped_data").rglob("*.txt")):
        raise RuntimeError("Scraped source documents are missing; restore them or run data maintenance.")
    # Ask Ollama which models are installed.
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        installed = {item["name"] for item in response.json()["models"]}
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Cannot read Ollama models. Start Ollama (ollama serve) and retry.") from error
    missing = {MODEL_NAME, MODEL} - installed
    if missing:
        raise RuntimeError("Required Ollama models are missing. Run: " + "; ".join(f"ollama pull {name}" for name in sorted(missing)))
