"""Paths, environment and shared constants."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
XLAM_DIR = DATA_DIR / "xlam-60k"
XLAM_FILE = XLAM_DIR / "xlam_function_calling_60k.json"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Decision model: upstream checkpoint. Stored locally under models/laya
# (download once with scripts/download_model.py); falls back to the Hub id.
LAYA_HUB_ID = "convaiinnovations/laya"
LAYA_LOCAL_DIRNAME = "laya"

# Eval defaults.
SUBSET_SIZE = 500
SEED = 42


def load_env() -> None:
    """Populate os.environ from PROJECT_ROOT/.env (no dependency on python-dotenv).

    Existing environment variables win, so a real HF_TOKEN in the shell
    always overrides the .env file.
    """
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def hf_token() -> str | None:
    load_env()
    return os.environ.get("HF_TOKEN") or None


def laya_model_path() -> str:
    """Local checkpoint path if downloaded, else the Hub id (downloads on load)."""
    local = MODELS_DIR / LAYA_LOCAL_DIRNAME
    if local.exists() and any(local.iterdir()):
        return str(local)
    return os.environ.get("LAYA_MODEL") or LAYA_HUB_ID
