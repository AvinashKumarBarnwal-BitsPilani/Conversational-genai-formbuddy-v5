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
