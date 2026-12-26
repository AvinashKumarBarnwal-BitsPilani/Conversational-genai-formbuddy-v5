"""Whisper must never stop a notebook run: if the GPU can't be used (Colab, 26 Dec 2026: CTranslate2 wanted
libcublas.so.12 on a CUDA 13 runtime), load_model() falls back to the CPU."""
import sys
import types

from formbuddy.perception import asr


class _FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: the GPU copy fails on its first call, like the missing cuBLAS."""

    made = []

    def __init__(self, path, device, compute_type):
        self.device, self.compute_type = device, compute_type
        _FakeWhisper.made.append((device, compute_type))

    def detect_language(self, wav):
        if self.device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return "en", 1.0, [("en", 1.0)]


def test_gpu_failure_falls_back_to_cpu(monkeypatch):
    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = _FakeWhisper
    fwu = types.ModuleType("faster_whisper.utils")
    fwu._MODELS = {"large-v3-turbo": "repo/turbo"}
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fwu)
    monkeypatch.setattr(asr, "device", lambda: "cuda")
    monkeypatch.setattr(asr, "hf_snapshot", lambda repo: f"/models/{repo}")
    monkeypatch.setattr(asr, "profile", lambda: {"asr": {"model": "large-v3-turbo", "compute_type": "int8_float16"}})
    monkeypatch.setattr(asr, "preload_cuda12_blas", lambda: [])
    asr.load_model.cache_clear()
    _FakeWhisper.made.clear()
    try:
        m = asr.load_model()
    finally:
        asr.load_model.cache_clear()
    assert _FakeWhisper.made == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert m.device == "cpu"


def test_preload_is_a_no_op_off_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert asr.preload_cuda12_blas() == []
