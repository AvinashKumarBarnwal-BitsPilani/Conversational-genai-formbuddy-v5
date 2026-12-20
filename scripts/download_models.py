"""Download the open-weight models for the active profile and pin their exact revisions.

Files go to the Hugging Face cache (HF_HOME, e.g. D:/hf-cache on the laptop). The resolved
commit hash of every repo is written to configs/model_revisions.json, and the loaders
use that hash, so laptop and Colab run byte-identical weights (assignment D1: "versions pinned").

Run:  python scripts/download_models.py               (models of FORMBUDDY_PROFILE)
      python scripts/download_models.py --profile colab
      python scripts/download_models.py --only asr vad
"""
from __future__ import annotations

import argparse
import json
import sys

from formbuddy.config import CONFIG_DIR, hf_patterns, models_config  # imported first: loads .env (HF_HOME) before HF libs

REVISIONS_FILE = CONFIG_DIR / "model_revisions.json"

def whisper_repo(name: str) -> str:
    """Map a faster-whisper size name ("small", "large-v3-turbo") to its CTranslate2 Hugging Face repo."""
    from faster_whisper.utils import _MODELS  # faster-whisper's own alias table

    if name not in _MODELS:
        raise ValueError(f"Unknown faster-whisper model {name!r}; known: {sorted(_MODELS)}")
    return _MODELS[name]


def repos_for(profile: dict, only: set[str] | None) -> dict[str, str]:
    """List {role: hf_repo} to download for one profile (VAD ships inside the silero-vad pip package)."""
    roles = {
        "vlm": profile["vlm"]["model"],
        "embedding": profile["embedding"]["model"],
        "asr": whisper_repo(profile["asr"]["model"]),
        "tts_hi": profile["tts"]["hi"],
        "tts_en": profile["tts"]["en"],
    }
    return {r: repo for r, repo in roles.items() if not only or r.split("_")[0] in only}


def download(repo: str) -> str:
    """Download one repo (only the needed files) and return the commit hash that was fetched."""
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(repo).sha
    snapshot_download(repo, revision=sha, allow_patterns=hf_patterns(repo))
    return sha


def main(argv: list[str] | None = None) -> None:
    """Download every model of the chosen profile and merge their revisions into model_revisions.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None, help="laptop or colab (default: FORMBUDDY_PROFILE)")
    ap.add_argument("--only", nargs="*", help="roles to fetch: vlm embedding asr tts")
    args = ap.parse_args(argv)

    from formbuddy.config import profile_name

    name = args.profile or profile_name()
    prof = models_config()["profiles"][name]
    pinned = json.loads(REVISIONS_FILE.read_text(encoding="utf-8")) if REVISIONS_FILE.exists() else {}

    for role, repo in repos_for(prof, set(args.only) if args.only else None).items():
        print(f"[{name}] {role:<9} {repo} ...", flush=True)
        pinned[repo] = download(repo)
        print(f"           pinned @ {pinned[repo][:12]}", flush=True)

    # re-read right before writing, so two downloads running in parallel don't drop each other's entries
    latest = json.loads(REVISIONS_FILE.read_text(encoding="utf-8")) if REVISIONS_FILE.exists() else {}
    latest.update(pinned)
    REVISIONS_FILE.write_text(json.dumps(dict(sorted(latest.items())), indent=2) + "\n", encoding="utf-8")
    print(f"Revisions written to {REVISIONS_FILE.name}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
