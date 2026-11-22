"""Rutas y constantes compartidas por los notebooks y scripts del proyecto."""
import os
from pathlib import Path

# Carpeta raíz del repositorio (la que contiene src/, notebooks/, etc.)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _find_data_dir() -> Path:
    """Busca la carpeta del dataset en este orden.

    1. La variable de entorno DEEPGUARD_DIR, si existe.
    2. data/raw/DeepGuardDB_v1 dentro del repositorio.
    3. ../DeepGuardDB_v1/DeepGuardDB_v1, es decir, junto al repositorio.
    """
    candidates = []
    if os.environ.get("DEEPGUARD_DIR"):
        candidates.append(Path(os.environ["DEEPGUARD_DIR"]))
    candidates += [
        PROJECT_ROOT / "data" / "raw" / "DeepGuardDB_v1",
        PROJECT_ROOT.parent / "DeepGuardDB_v1" / "DeepGuardDB_v1",
    ]
    for path in candidates:
        if (path / "json_files").is_dir():
            return path
    raise FileNotFoundError(
        "No se encontró DeepGuardDB. Revisa data/README.md o define DEEPGUARD_DIR."
    )


DATA_DIR = _find_data_dir()
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Carpeta de cada generador y el nombre que usa en el campo "platform" del JSON
GENERATORS = {
    "SD": {"folder": "SD_dataset", "platform": "sd"},
    "DALLE3": {"folder": "DALLE_dataset", "platform": "dall-E3"},
    "IMAGEN": {"folder": "IMAGEN_dataset", "platform": "im"},
    "GLIDE": {"folder": "GLIDE_dataset", "platform": "GLIDE"},
}

LABELS = ["real", "fake"]
SEED = 42
