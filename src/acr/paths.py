"""Local inputs for licensed data, checkpoints and archived experiment receipts."""

from os import environ
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(environ.get("ACR_ASSETS", ROOT / "local-assets")).expanduser()
CARE = Path(environ.get("ACR_CARE", ASSETS / "CARE")).expanduser()
MODELS = Path(environ.get("ACR_MODELS", CARE / "models")).expanduser()
ESCONV = Path(environ.get("ACR_ESCONV", CARE / "data/raw/esconv")).expanduser()
PRIOR_RAG = Path(environ.get("ACR_PRIOR_RAG", ASSETS / "state-support-rag-20261116")).expanduser()
PRIOR_CARE = Path(environ.get("ACR_PRIOR_CARE", ASSETS / "care-ei-20261116")).expanduser()
METRIC_AUDIT = Path(environ.get("ACR_METRIC_AUDIT", ASSETS / "layer17-audit")).expanduser()
