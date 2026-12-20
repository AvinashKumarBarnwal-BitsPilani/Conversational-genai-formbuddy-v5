"""Project paths and runtime-profile config (laptop vs colab)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
TOOL_DB_DIR = DATA_DIR / "tool_db"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"

load_dotenv(ROOT / ".env")


def funsd_dir() -> Path:
    """Folder holding FUNSD's training_data/ and testing_data/.

    FUNSD is not redistributed with this repo (non-commercial licence), so the
    location comes from FUNSD_DIR. A relative path is resolved from the repo root.
    """
    p = Path(os.getenv("FUNSD_DIR", "../dataset/dataset"))
    return p if p.is_absolute() else (ROOT / p).resolve()


def profile_name() -> str:
    """Active runtime profile name from FORMBUDDY_PROFILE ("laptop" by default)."""
    return os.getenv("FORMBUDDY_PROFILE", "laptop")


@lru_cache(maxsize=1)
def models_config() -> dict:
    """Read configs/models.yaml once and cache it (model stack per profile + thresholds)."""
    with open(CONFIG_DIR / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def profile() -> dict:
    """Model settings for the active profile (FORMBUDDY_PROFILE)."""
    cfg = models_config()
    name = profile_name()
    if name not in cfg["profiles"]:
        raise ValueError(f"Unknown FORMBUDDY_PROFILE={name!r}; choose from {list(cfg['profiles'])}")
    return cfg["profiles"][name]


def thresholds() -> dict:
    """Repair-path thresholds (ASR confidence, blur, CLIP probability) from configs/models.yaml."""
    return models_config()["thresholds"]


def languages() -> dict:
    """Supported languages block from configs/models.yaml (primary en, second hi)."""
    return models_config()["languages"]


@lru_cache(maxsize=1)
def pinned_revisions() -> dict[str, str]:
    """{hf_repo: commit_sha} written by scripts/download_models.py; empty if not downloaded yet."""
    p = CONFIG_DIR / "model_revisions.json"
    if not p.exists():
        return {}
    import json

    return json.loads(p.read_text(encoding="utf-8"))


# Files each loader needs. Skips duplicate TF/Flax/PyTorch-.bin weights in Transformers repos;
# faster-whisper (CTranslate2) repos keep their weights in model.bin, so those get "*.bin".
_HF_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt", "vocab*"]


# Repos that ship weights only as PyTorch .bin (no safetensors) at the pinned revision.
_BIN_WEIGHTS = {"openai/clip-vit-base-patch32": "pytorch_model.bin", "openai/clip-vit-large-patch14": "pytorch_model.bin"}


def hf_patterns(repo: str) -> list[str]:
    """allow_patterns for one repo. Download and load MUST use the same list, or the cache counts as incomplete."""
    if "whisper" in repo.lower():
        return _HF_PATTERNS + ["*.bin"]
    if repo in _BIN_WEIGHTS:
        return _HF_PATTERNS + [_BIN_WEIGHTS[repo]]
    return list(_HF_PATTERNS)


def hf_snapshot(repo: str) -> str:
    """Local folder of a Hugging Face repo at its pinned revision (downloads only the needed files if missing)."""
    from huggingface_hub import snapshot_download

    rev = pinned_revisions().get(repo)
    try:
        return snapshot_download(repo, revision=rev, allow_patterns=hf_patterns(repo), local_files_only=True)
    except Exception:  # not cached yet -> fetch it once
        return snapshot_download(repo, revision=rev, allow_patterns=hf_patterns(repo))


def device() -> str:
    """'cuda' when a GPU is visible (Colab T4), otherwise 'cpu' (laptop)."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
