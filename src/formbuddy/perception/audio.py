"""Audio input helpers: every clip becomes 16 kHz mono float32, the format Silero VAD and Whisper expect."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def load_audio(src: str | Path | np.ndarray, sr: int | None = None) -> np.ndarray:
    """Load a clip (.wav/.m4a/.mp3 path, or an array + its sample rate) as 16 kHz mono float32 in [-1, 1].

    Files are decoded with PyAV (bundled ffmpeg), so no system ffmpeg is needed.
    Arrays (e.g. from the Gradio mic) are resampled if sr != 16 kHz.
    """
    if isinstance(src, (str, Path)):
        return decode_file(Path(src))

    wav = np.asarray(src)
    if np.issubdtype(wav.dtype, np.integer):  # int16 PCM from a mic -> float in [-1, 1] (before mixing!)
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
    if wav.ndim == 2:  # (samples, channels) -> mono
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr and sr != SAMPLE_RATE:
        wav = resample(wav, sr, SAMPLE_RATE)
    return wav


def decode_file(path: Path) -> np.ndarray:
    """Decode any audio file (.wav/.m4a/.mp3/...) to 16 kHz mono float32 with PyAV's resampler."""
    import av

    if not path.exists():
        raise FileNotFoundError(path)
    chunks: list[np.ndarray] = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush what the resampler still holds
            chunks.append(out.to_ndarray().reshape(-1))
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample with torchaudio's band-limited sinc filter (good enough for speech)."""
    import torch
    import torchaudio.functional as AF

    return AF.resample(torch.from_numpy(wav), sr_in, sr_out).numpy().astype(np.float32)


def duration_s(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Clip length in seconds."""
    return len(wav) / sr
